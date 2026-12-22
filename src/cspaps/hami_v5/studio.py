"""Bounded local Blender work queue isolated from the monitoring workers."""

from __future__ import annotations

import logging
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ..hami_v3.common import sha
from ..hami_v4.spec import ROOT, digest, read, write
from . import afd, catalog, examples, photography
from .film_options import DEFAULTS, appearance, pipeline
from ..hami_v4.exchange import decoded
from ..hami_v4.shots import frames
from ..hami_v4.spec import clean
from .capture import CAPTURE_ID
from .contract import iso
from .terrain import TERRAIN, terrain_view

LOG = logging.getLogger("hami.v5.studio")
QUALITIES = {"preview": (1280, 8), "report": (1920, 24), "exhibit": (3840, 48)}
ASSETS = ("engineering.mp4", "show.mp4", "storyboard.jpg", "editable.blend", "frames.csv", "preview.png", "blender_check.json",
          "resources.json", "composition.json", "blender-layout.csv", "probe.json", "sample-clock.csv")
SAMPLE = re.compile(r"sample-\d{6}\.png")
JOB_ID = re.compile(r"V5F-[a-f0-9]{16}")
REQUIRED = frozenset(("case", "sha", "quality", "mode", "branch", "duration", "fps", "speed",
                     "start", "style", "cameras", "path"))
OPTIONS = REQUIRED.union(DEFAULTS)


def atomic(path, obj):
    tmp = path.with_name("." + path.name + ".tmp")
    write(tmp, obj)
    tmp.replace(path)


def stamp(folder, **kwargs):
    file = folder / "status.json"
    prev = read(file) if file.is_file() else {}
    result = dict(prev, **kwargs, updated=iso(time.time()))
    atomic(file, result)
    return result


def checked(options, scene, root, *, recording=False):
    if not isinstance(options, dict) or not REQUIRED <= set(options) <= OPTIONS:
        raise ValueError("渲染字段不完整，请从渲染中心发起")
    q, mode = options.get("quality"), options.get("mode")
    branch, style = options.get("branch"), options.get("style")
    fps, duration = options.get("fps"), options.get("duration")
    cams, path = options.get("cameras"), options.get("path")
    if not isinstance(q, str) or q not in QUALITIES or mode not in ("sample", "film"):
        raise ValueError("渲染档位或作业类型无效")
    if not isinstance(branch, str) or branch not in scene.data["branches"] or style not in ("custom", "path"):
        raise ValueError("该归档没有选中的策略或机位")
    if type(fps) is not int or fps not in (12, 24, 30) or type(duration) is not int or not 1 <= duration <= 90:
        raise ValueError("渲染时长或帧率超出范围")
    start, speed = options.get("start"), options.get("speed")
    for value, lo, hi, label in (
        (start, scene.data["start"], scene.data["end"], "起始时刻"),
        (speed, 0.1, 100, "播放速度"),
    ):
        if type(value) not in (int, float) or not lo <= value <= hi:
            raise ValueError(label + "超出算例窗口")
    if options.get("sha") != scene.signature:
        raise ValueError("所选归档摘要已变化，请重新选择")
    if start + speed * duration > scene.data["end"] + 1.e-7:
        raise ValueError("片长与播放速度超出所选归档的时间范围")
    if not isinstance(cams, list) or len(cams) > 8 or any(not isinstance(c, str) or c not in "12345678" or len(c) != 1
                                                        for c in cams) or len(set(cams)) != len(cams):
        raise ValueError("机位编号无效")
    if style == "custom" and not cams:
        raise ValueError("请至少选择一个预设镜头")
    if style == "path":
        if not isinstance(path, list) or not 2 <= len(path) <= 16:
            raise ValueError("自由路径至少包含两个保存机位")
        for point in path:
            if (not isinstance(point, dict) or set(point) != {"to", "radius", "yaw", "pitch", "fov"}
                or not isinstance(point["to"], list) or len(point["to"]) != 3):
                raise ValueError("自定义机位字段不完整")
            values = [*point["to"], *(point[k] for k in ("radius", "yaw", "pitch", "fov"))]
            if (any(type(x) not in (float, int) or not -100000.0 <= x <= 100000.0 or not math.isfinite(x)
                    for x in values)
                or max(map(abs, point["to"])) > 25000 or not 1 <= point["radius"] <= 6500
                or not -1.57 <= point["pitch"] <= 1.57 or not 10 <= point["fov"] <= 110):
                raise ValueError("自定义机位范围无效")
    else:
        path = []
    if style == "path":
        cams = []
    if style == "path" and len(path) - 1 > fps * duration - 1:
        raise ValueError("影片帧数不足以覆盖全部关键点，请增加帧率或时长")
    width, samples = QUALITIES[q]
    return dict(id=scene.data["id"], sha=scene.signature, root=str(root), recording=recording,
                width=width, samples=samples, style=style, branch=branch, duration=duration, fps=fps,
                start=float(start), speed=float(speed), cameras=cams or ["1"], path=path, presentation="v5",
                **appearance(options, scene))


@dataclass
class Active:
    folder: Path
    process: subprocess.Popen


@lru_cache(maxsize=30)
def verified_file(file, signature, mtime, size):
    return sha(file) == signature


def sample_settings(options):
    """Frame budget compatibility. Deliberately independent of machine paths."""
    return {k: options.get(k) for k in ("id", "sha", "branch", "width", "samples", "style",
            "duration", "fps", "start", "speed", "cameras", "path", "visual_terrain_sha", "presentation",
            "focusId", "face", "layer", "receiverCell", "saltPaths", "volume", "rays", "pipeline")}


class Studio:
    def __init__(self, runtime, capture=None, *, use_systemd=True):
        self.root = Path(runtime) / "render-jobs"
        self.root.mkdir(parents=True, exist_ok=True)
        self.use_systemd = use_systemd and shutil.which("systemd-run") and shutil.which("systemctl")
        self.capture = capture
        self.lock = threading.RLock()
        self.active = None
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True, name="hami-render-queue")

    def launch(self):
        self.thread.start()

    def close(self):
        # A running scoped render may safely outlive the UI server. All
        # mutable state and encoded outputs stay under this job directory.
        self.done.set()
        self.thread.join(timeout=5)

    def _folders(self):
        return sorted(self.root.glob("V5F-*"), key=lambda p: p.stat().st_mtime, reverse=True)

    def listing(self):
        out = []
        with self.lock:
            for folder in self._folders()[:30]:
                try:
                    status = read(folder / "status.json")
                    if status["id"] != folder.name:
                        continue
                    item = dict(status, assets=list(status.get("files") or {}))
                    if item["state"] == "running" and (folder / ".pause").exists():
                        item.update(state="pausing", message="已请求暂停，等待本帧写完")
                    item.pop("files", None)
                    out.append(item)
                except (OSError, ValueError, KeyError):
                    continue
        return out

    def resolve(self, req):
        if not isinstance(req, dict) or not isinstance(req.get("case"), str):
            raise ValueError("请选择一个带光热时间轴的封存来源")
        case_id = req["case"]
        clip = bool(CAPTURE_ID.fullmatch(case_id))
        if clip and self.capture is None:
            raise ValueError("当前服务未启用虚拟片段")
        if clip:
            root = self.capture.folder(case_id)
            sc = self.capture.scene(case_id)
            title = sc.data["branches"]["recorded"]["summary"]["title"]
            terrain_src, terrain_digest = root / "terrain.json", sc.data["terrainSha"]
        else:
            trials = self.root.parent / "afd-jobs"
            sc = catalog.scene(case_id, trials)
            if case_id in examples.IDS:
                root, title = examples.path(case_id), examples.item(case_id)["title"]
            elif sc.data["id"] in examples.PREBUILT:
                root, title = examples.path(sc.data["id"]), catalog.lessons()[case_id]["title"]
            elif afd.TRIAL.fullmatch(case_id):
                root, title = afd.run_path(trials, case_id), afd.title(sc.data["cfg"])
            else:
                root = catalog.V4_OUT / "runs" / sc.data["id"]
                title = catalog.lessons()[case_id]["title"]
            terrain_src, terrain_digest = TERRAIN, (terrain_view() or {}).get("sha")
        options = checked(req, sc, root, recording=clip)
        if terrain_digest:
            options["visual_terrain_sha"] = terrain_digest
        options["pipeline"] = pipeline(sc)
        return sc, title, terrain_src, terrain_digest, options

    def preview(self, req):
        """Use the actual film clock and the exact offline projection in the browser."""
        sc, _, _, _, task = self.resolve(req)
        clock = frames(sc, task)
        review = photography.review_path(sc, clock, decoded(sc.data["terrain"], "<f4"))
        probes = photography.samples(clock)
        return clean(dict(settings=sample_settings(task), clockSha=digest(clean(clock)),
                          frames=clock, composition=review,
                          samples=[dict(frame=x["probeSourceFrame"], reason=x["reason"]) for x in probes]))

    def submit(self, req):
        sc, title, terrain_src, terrain_digest, options = self.resolve(req)
        case_id = req["case"]
        with self.lock:
            if sum(x["state"] in ("queued", "running", "pausing") for x in self.listing()) >= 4:
                raise ValueError("渲染队列已满，稍后再提交")
            schedule = sample_settings(options)
            probe = next((s for s in self.listing() if s.get("mode") == "sample" and
                          s["state"] == "complete" and s.get("settings") == schedule and s.get("budget")), None)
            if req["mode"] == "film" and probe is None:
                raise ValueError("请先使用本次的镜头、时钟和质量设置实测代表性样帧")
            if req["mode"] == "film":
                if options["budgetSeconds"] and probe["budget"]["upperSeconds"] > options["budgetSeconds"]:
                    raise ValueError("同配置实测估计上限超过预算，请缩短影片或调整限额后重新评估")
                if probe["budget"].get("encodingMeasuredSeconds") is None:
                    raise ValueError("编码环境未实测，请核对 FFmpeg 并重新提交样帧")
                if probe["budget"].get("unmeasured"):
                    raise ValueError("代表镜段未全部实测，不能据此提交成片")
                for name in ("storyboard.jpg", "blender_check.json", "composition.json", "resources.json"):
                    self.asset(probe["id"], name)
                options["probeClockSha"] = probe["budget"]["clockSha"]
                options["probeDevices"] = probe["budget"]["devices"]
            identifier = "V5F-" + uuid.uuid4().hex[:16]
            dest = self.root / identifier
            dest.mkdir(exist_ok=False)
            mode, quality = req["mode"], req["quality"]
            if terrain_digest:
                shutil.copyfile(terrain_src, dest / "terrain.json")
                if sha(dest / "terrain.json") != terrain_digest:
                    raise ValueError("地形资产校验失败，请重新提交")
            config = dict(task=options, mode=mode, quality=quality, case=case_id, request=identifier)
            atomic(dest / "request.json", dict(config, seal=digest(config)))
            return stamp(dest, id=identifier, case=case_id, mode=mode, quality=quality,
                         branch=options["branch"], style=options["style"], run=sc.data["id"], sha=sc.signature,
                         terrainSha=options.get("visual_terrain_sha"),
                         settings=schedule, budgetSeconds=options.get("budgetSeconds"), probe=probe["id"] if probe and mode == "film" else None,
                         caption=title + (" · 样帧" if mode == "sample" else " · Blender 成片"),
                         state="queued", message="本地离线渲染排队", progress=0, files={})

    def control(self, req):
        if (not isinstance(req, dict) or set(req) != {"id", "action"} or not isinstance(req["id"], str)
                or not JOB_ID.fullmatch(req["id"]) or req["action"] not in ("pause", "resume", "stop", "retry")):
            raise ValueError("请选择要暂停或继续的本机渲染任务")
        folder = self.root / req["id"]
        with self.lock:
            current = read(folder / "status.json")
            if current["id"] != req["id"]:
                raise ValueError("本地任务编号不匹配")
            marker = folder / ".pause"
            state = current["state"]
            if req["action"] in ("pause", "stop"):
                if req["action"] == "stop" and state in ("queued", "paused", "failed"):
                    return stamp(folder, state="stopped", message="已停止，保留已完成的帧")
                if state == "queued":
                    return stamp(folder, state="paused", message="尚未开始，已暂停")
                if state == "running" and current.get("phase") != "encoding":
                    if req["action"] == "stop":
                        (folder / ".stop").touch()
                    marker.touch()
                    return dict(id=req["id"], state="pausing", message="等待当前帧写完并保留进度")
                raise ValueError("只有排队或渲染中的任务能够暂停，编码阶段请等待完成")
            if state not in (("failed",) if req["action"] == "retry" else ("paused", "stopped")):
                raise ValueError("作业仍在运行或已经完成，无法重启")
            if self.active and self.active.folder == folder and self.active.process.poll() is None:
                raise ValueError("渲染器正在释放显存，请稍后继续")
            if sum(x["state"] in ("queued", "running", "pausing") for x in self.listing()) >= 4:
                raise ValueError("渲染队列已满，稍后再继续")
            request = read(folder / "request.json")
            original = request.pop("seal")
            if (digest(request) != original or request["request"] != req["id"]
                    or request["task"]["sha"] != current["sha"]):
                raise ValueError("任务摘要已改变，不能继续")
            (folder / ".stop").unlink(missing_ok=True)
            marker.unlink(missing_ok=True)
            return stamp(folder, state="queued", phase="resume", message="已重新排队，保留此前完整帧")

    def asset(self, job, name):
        if not JOB_ID.fullmatch(job) or (name not in ASSETS and not SAMPLE.fullmatch(name)):
            raise FileNotFoundError("渲染资源不存在")
        folder = self.root / job
        s = read(folder / "status.json")
        file = folder / name
        st = file.stat()
        if s["id"] != job or s["state"] != "complete" or name not in s["files"]:
            raise ValueError("作业尚未完成")
        if not verified_file(str(file), s["files"][name], st.st_mtime_ns, st.st_size):
            raise ValueError("影片文件摘要不匹配")
        return file

    def start(self, folder):
        cmd = [sys.executable, "-u", "-m", "cspaps.hami_v5.render_worker", str(folder)]
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src"),
               "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
               "BLIS_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
        if "HAMI_V5_RENDER_DEVICES" in env:
            env["CUDA_VISIBLE_DEVICES"] = env["HAMI_V5_RENDER_DEVICES"]
        scoped = self.use_systemd and not (os.environ.get("HAMI_V5_RENDER_LOCAL") == "1")
        if scoped:
            cmd = [shutil.which("systemd-run"), "--user", "--quiet", "--collect", "--wait", "--pipe",
                   "--unit=hami-v5-render-" + folder.name[4:],
                   "--working-directory=" + str(ROOT),
                   "--property=CPUQuota=500%", "--property=MemoryHigh=15G", "--property=MemoryMax=22G",
                   "--property=Nice=10", "--setenv=PYTHONPATH=" + str(ROOT / "src"),
                   "--setenv=OPENBLAS_NUM_THREADS=1", "--setenv=OMP_NUM_THREADS=1",
                   "--setenv=NUMBA_NUM_THREADS=1",
                   *[("--setenv=" + k + "=" + env[k]) for k in ("HAMI_BLENDER_PYTHON", "CUDA_VISIBLE_DEVICES",
                                                               "CUDA_DEVICE_ORDER", "LD_LIBRARY_PATH", "HAMI_V4_OUT") if k in env],
                   *cmd]
        elif shutil.which("nice"):
            cmd = ["nice", "-n", "10", *cmd]
        with (folder / "worker.log").open("ab") as handle:
            self.active = Active(folder, subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=handle,
                                                         stderr=subprocess.STDOUT, start_new_session=True))

    def loop(self):
        while not self.done.wait(0.55):
            with self.lock:
                try:
                    current = self.active
                    if current is not None:
                        code = current.process.poll()
                        if code is None:
                            continue
                        self.active = None
                        if code != 0:
                            s = read(current.folder / "status.json")
                            if s["state"] not in ("complete", "paused", "failed", "stopped"):
                                stamp(current.folder, state="failed",
                                      message="渲染进程退出，细节见本地作业日志")
                    for folder in reversed(self._folders()):
                        if not (folder / "status.json").is_file():
                            continue
                        s = read(folder / "status.json")
                        if s.get("state") == "queued":
                            stamp(folder, state="running", message="启动隔离的 Blender 作业")
                            try:
                                self.start(folder)
                            except OSError as exc:
                                stamp(folder, state="failed", message="无法启动本机渲染进程")
                                LOG.error("Render launch failed: %s", exc)
                            break
                except (OSError, ValueError) as exc:
                    LOG.warning("Reading render queue: %s", exc)
