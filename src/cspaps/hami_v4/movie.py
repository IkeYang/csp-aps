"""Local Blender queue. Atomic frame files, resume, strict run binding and resource ceilings."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from ..hami_v3.common import csv_out
from .archive import folder_for, new_id, safe_id
from .exchange import load_scene
from .resources import ensure_capacity, memory_budget, pools, render_capacity, reserve_gib
from .shots import frames
from .spec import NOTE, OUT, ROOT, clean, digest, read, write

TOOL = ROOT / "scripts/hami_v4_blender.py"
EXPORTS = {
    "engineering.mp4",
    "show.mp4",
    "frames.csv",
    "editable.blend",
    "blender_check.json",
    "storyboard.jpg",
}


@contextmanager
def render_slot(job=None):
    """One local Blender pool across GUI/CLI and output trees. OS releases on exit."""
    cache = Path(os.environ.get("HAMI_V4_LOCK_DIR", Path.home() / ".cache/cspaps"))
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / "hami-render.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError) as exc:
            lock.seek(0)
            label = lock.read(128).decode("ascii", "ignore") or "Blender"
            raise BlockingIOError(label) from exc
        if job:
            lock.seek(0)
            lock.truncate()
            lock.write(safe_id(job).encode("ascii"))
            lock.flush()
        yield


def active_job():
    try:
        with render_slot():
            return None
    except BlockingIOError as exc:
        return str(exc)


def signature(file):
    h = hashlib.sha256()
    with Path(file).open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def binder():
    return digest(
        {
            p.name: signature(p)
            for p in (
                TOOL,
                Path(__file__).with_name("shots.py"),
                Path(__file__).with_name("exchange.py"),
                ROOT / "scripts/build_hami_blender_scene.py",
            )
        }
    )


def path_for(id_, job):
    return OUT / "films" / safe_id(id_) / safe_id(job)


def studio_clip(id_):
    """Optional read-only sibling bundle. Only a release-pinned clip may match a local run."""
    configured = os.environ.get("HAMI_STUDIO_KIT")
    if not configured and not (ROOT / ".aps-v4/.hami-v4").is_file():
        return None
    root = Path(configured).expanduser() if configured else ROOT.parent / "Hami-APS-V4-studio"
    if not (root / "studio.json").is_file():
        return None
    try:
        record = read(root / "studio.json")["runs"].get(safe_id(id_))
        if not record:
            return None
        name, job = record["name"], safe_id(record["film"])
        release = read(ROOT / "cases/hami_v4/release.json")
        if name not in release["films"] or release["films"][name] != job:
            return None
        folder = root / name
        status_file = folder / "status.json"
        if signature(status_file) != record["status_sha256"]:
            return None
        status = read(status_file)
        if status["id"] != job or status["status"] != "完成" or status["run"] != id_:
            return None
        return job, folder
    except (AttributeError, TypeError, KeyError, ValueError, OSError):
        return None


def media_folder(id_, job):
    # A partial or damaged local render must never be masked with a different copy.
    folder = path_for(id_, job)
    if folder.exists():
        return folder
    archived = studio_clip(id_)
    return archived[1] if archived and archived[0] == job else folder


def status(folder, **changes):
    p = folder / "status.json"
    data = read(p) if p.is_file() else {}
    data.update(changes)
    write(folder / "status.tmp", data)
    (folder / "status.tmp").replace(p)
    return data


def details(id_, job):
    folder = media_folder(id_, job)
    data = read(folder / "status.json")
    meta = read(folder_for(id_) / "manifest.json")
    cfg = read(folder / "task.json")
    if (
        data["id"] != job
        or data["run"] != id_
        or meta["id"] != id_
        or cfg["id"] != id_
        or data["sha"] != meta["files"]["scene.json"]
        or cfg["sha"] != data["sha"]
        or digest(cfg) != data["task"]
    ):
        raise ValueError("视频与本次仿真绑定不一致")
    return data


def films(id_):
    result = []
    runs = {p.name: p for p in (OUT / "films" / safe_id(id_)).glob("FILM-*") if p.is_dir()}
    archived = studio_clip(id_)
    if archived:
        runs.setdefault(*archived)
    for job, folder in sorted(runs.items(), reverse=True):
        try:
            d = details(id_, job)
            if d["status"] == "完成" and not all((folder / name).is_file() for name in d["files"]):
                continue
            if d["status"] == "渲染中" and active_job() != d["id"]:
                d.update(status="已中断", message="渲染进程已退出，可校验已有帧并续渲")
            # Keep failed builds visible without offering a resume that the binder will reject.
            if d["status"] not in ("完成", "渲染中"):
                d["resumable"] = read(folder / "task.json").get("binder") == binder()
            if (folder / "resources.json").is_file():
                budget = read(folder / "resources.json")
                d.update(
                    gpu_count=sum(v is not None for v in budget["gpus"]),
                    cpu_slots=len(budget["cores"]),
                    reserve_gib=budget["reserve_gib"],
                )
            result.append({**d, "files": list(d["files"]), "studio": folder != path_for(id_, job)})
        except (ValueError, KeyError, OSError):
            continue
    return result


def asset(id_, job, name):
    f = media_folder(id_, job)
    entry = details(id_, job)
    if entry["status"] != "完成" or name not in EXPORTS or name not in entry["files"]:
        raise ValueError("本次仿真尚无可用成片")
    p = f / name
    if signature(p) != entry["files"][name]:
        raise ValueError("成片摘要不匹配")
    return p


def playback(id_, job):
    """Return the signed frame clock, in display order, without the duplicate split-screen frames."""
    entry = details(id_, job)
    path = media_folder(id_, job) / "clock.json"
    if entry["status"] != "完成" or signature(path) != entry["clock_sha256"]:
        raise ValueError("成片未完成或帧时钟摘要不匹配")
    clock = read(path)
    fps = entry["fps"]
    count = fps * entry["duration"]
    used = set()
    rows = []
    if not 0 < count <= len(clock):
        raise ValueError("成片时钟不完整")
    for i, frame in enumerate(clock, start=1):
        if (
            frame["run_id"] != id_
            or frame["sha"] != entry["sha"]
            or frame["frame"] != i
            or i <= count
            and (frame["video_frame"] != i or frame["branch"] != entry["branch"])
            or abs(frame["video_s"] - (frame["video_frame"] - 1) / fps) > 1e-8
        ):
            raise ValueError("影片帧与仿真数据不一致")
        if i > count:
            continue
        row = {
            key: frame[key]
            for key in (
                "sim_s",
                "action",
                "plan",
                "online",
                "eye",
                "target",
                "fov",
                "camera",
                "shot",
                "focus",
            )
        }
        ref = frame.get("reference")
        if ref is not None:
            if not isinstance(ref, int) or not count < ref <= len(clock) or ref in used:
                raise ValueError("影片对照帧缺失或重复")
            used.add(ref)
            pair = clock[ref - 1]
            if any(pair[k] != frame[k] for k in ("video_frame", "requested_s", "eye", "target", "fov")):
                raise ValueError("影片双视窗时钟或相机不一致")
            row["reference"] = {k: pair[k] for k in ("sim_s", "branch", "action", "plan", "online")}
        rows.append(row)
    if count + len(used) != len(clock):
        raise ValueError("影片含未匹配的对照帧")
    return dict(
        id=job,
        run=id_,
        sha=entry["sha"],
        clock=entry["clock_sha256"],
        branch=entry["branch"],
        fps=fps,
        frames=rows,
    )


def pause(data):
    id_, job = data["id"], data["film"]
    current = details(id_, job)
    if current["status"] != "渲染中":
        raise ValueError("任务当前不在渲染状态")
    (path_for(id_, job) / ".pause").touch()
    return {"ok": True}


def check_options(scene, data):
    if set(data) - {
        "id",
        "sha",
        "style",
        "branch",
        "duration",
        "width",
        "fps",
        "samples",
        "start",
        "speed",
        "cameras",
        "path",
    }:
        raise ValueError("渲染字段不正确")
    if data.get("sha", scene.signature) != scene.signature:
        raise ValueError("渲染任务 SHA-256 不匹配")
    cfg = dict(
        id=scene.data["id"],
        sha=scene.signature,
        branch="aps",
        style="custom",
        duration=15,
        width=1280,
        fps=24,
        samples=10,
        start=scene.data["start"],
        speed=4.0,
        cameras=["1", "5", "7"],
        path=[],
    )
    cfg.update(data)
    if cfg["style"] not in ("custom", "path", "story") or cfg["branch"] not in scene.data["branches"]:
        raise ValueError("镜头模式或策略分支不存在")
    if any(type(cfg[k]) != int for k in ("fps", "duration", "width", "samples")):
        raise ValueError("时长、分辨率、采样与帧率均须为整数")
    if (
        cfg["fps"] not in (12, 24, 30)
        or cfg["width"] not in (640, 960, 1280, 1920)
        or not 1 <= cfg["duration"] <= 120
        or not 1 <= cfg["samples"] <= 64
    ):
        raise ValueError("分辨率、时长或采样超出范围")
    if cfg["style"] == "story":
        if "hold" not in scene.data["branches"] or scene.data["origin"] != "V4":
            raise ValueError("工程分镜需要 V4 对照分支")
        cfg.update(branch="aps", start=scene.data["start"])
    if not scene.data["start"] <= cfg["start"] <= scene.data["end"] or not 0.1 <= cfg["speed"] <= 100:
        raise ValueError("起始秒或播放速度超出范围")
    if cfg["style"] != "custom":
        cfg["cameras"] = ["1"]
    if (
        not isinstance(cfg["cameras"], list)
        or not 1 <= len(cfg["cameras"]) <= 16
        or not all(c in list("12345678") for c in cfg["cameras"])
    ):
        raise ValueError("请至少选择一台预设相机")
    if cfg["style"] == "path":
        if not isinstance(cfg["path"], list) or not 2 <= len(cfg["path"]) <= 32:
            raise ValueError("路径至少需要两台相机")
        for c in cfg["path"]:
            if (
                not isinstance(c, dict)
                or not isinstance(c["to"], list)
                or len(c["to"]) != 3
                or not np.isfinite(
                    np.array([*c["to"], c["radius"], c["yaw"], c["pitch"], c["fov"]], float)
                ).all()
                or max(map(abs, c["to"])) > 25000
                or not 1 <= c["radius"] <= 6000
                or not 10 <= c["fov"] <= 110
            ):
                raise ValueError("自定义机位超出范围")
    else:
        cfg["path"] = []
    return cfg


def gpu_list():
    """Measure live free VRAM in a short-lived interpreter, leaving no solver CUDA context."""
    code = """import json,cupy as cp
gpus=[]
for k in range(cp.cuda.runtime.getDeviceCount()):
    try:
        with cp.cuda.Device(k):
            free,total=cp.cuda.runtime.memGetInfo()
            if free>=max(5*2**30,.43*total):
                gpus.append((k,int(free)))
    except cp.cuda.runtime.CUDARuntimeError:
        continue
print(json.dumps(gpus))"""
    try:
        p = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, timeout=25, text=True, check=True
        )
        choices = sorted(json.loads(p.stdout), key=lambda r: -r[1])
    except (ValueError, subprocess.SubprocessError, OSError):
        return []
    allowed = os.environ.get("CUDA_VISIBLE_DEVICES")
    return [allowed.split(",")[i] if allowed else str(i) for i, _ in choices]


def render(request, notify=print, identifier=None):
    job = safe_id(request.get("resume") or identifier or new_id("FILM"))
    with render_slot(job):
        return _render(request, notify, job)


def _render(request, notify, job):
    id_ = safe_id(request["id"])
    run = folder_for(id_)
    scene = load_scene(run, id_, request.get("sha"))
    folder = path_for(id_, job)
    if request.get("resume"):
        old = details(id_, job)
        if old["status"] == "完成":
            return job
        cfg = read(folder / "task.json")
        if cfg["binder"] != binder() or Path(cfg["root"]).resolve() != run.resolve():
            raise ValueError("场景生成代码或结果目录已改变，请新建渲染任务")
        if (folder / "editable.blend").is_file() and old.get("blend_sha256"):
            if signature(folder / "editable.blend") != old["blend_sha256"]:
                raise ValueError("可编辑工程已修改，不能混用之前的成帧")
        (folder / ".pause").unlink(missing_ok=True)
    else:
        cfg = check_options(scene, request)
        cfg.update(root=str(run), binder=binder())
        folder.mkdir(exist_ok=False, parents=True)
        write(folder / "task.json", cfg)
    status(
        folder,
        id=job,
        run=id_,
        sha=scene.signature,
        status="渲染中",
        branch=cfg["branch"],
        task=digest(cfg),
        width=cfg["width"],
        duration=cfg["duration"],
        fps=cfg["fps"],
        style=cfg["style"],
        files={},
        message="核对渲染输入",
        notice=NOTE,
    )

    def progress(label):
        notify(label)
        status(folder, message=label)

    def stopped():
        if not (folder / ".pause").exists():
            return False
        status(folder, status="已暂停", message="已保留完成帧与可编辑场景")
        return True

    try:
        bp = Path(os.environ.get("HAMI_BLENDER_PYTHON", Path.home() / ".cache/cspaps-blender/bin/python"))
        if not bp.is_file():
            raise ValueError("未找到 Blender 独立解释器，请检查 HAMI_BLENDER_PYTHON")
        if not all(shutil.which(k) for k in ("ffmpeg", "ffprobe")):
            raise ValueError("请安装 ffmpeg 和 ffprobe")
        total = cfg["fps"] * cfg["duration"] * (1.25 if cfg["style"] == "story" else 1.0)
        ensure_capacity(folder, 4 + total * cfg["width"] ** 2 * 9 / 16 * 3.3 / 2**30)
        clock = frames(scene, cfg)
        if (
            request.get("resume")
            and (folder / "clock.json").exists()
            and digest(read(folder / "clock.json")) != digest(clock)
        ):
            raise ValueError("帧时钟不匹配，不能沿用旧帧")
        write(folder / "clock.json", clock)
        csv_out(folder / "frames.csv", clean(clock))
        baseenv = {
            **os.environ,
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "NUMBA_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "PYTHONNOUSERSITE": "1",
        }
        # Restrict the isolated process before importing Blender/TBB.
        group = [int(c) for c in os.environ.get("HAMI_V4_CPUS", "").split(",") if c]
        if not group:
            group = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [0]
        _, video = pools(group)

        def child(task, log, args=(), gpu=None, index=None):
            cores = (
                video if index is None else [video[index % len(video)], video[(index + 1) % len(video)]]
            )
            cmd = [str(bp), "-u", str(TOOL), task, str(folder), *args]
            if shutil.which("taskset"):
                cmd = ["taskset", "-c", ",".join(map(str, sorted(set(cores)))), *cmd]
            if shutil.which("nice"):
                cmd = ["nice", "-n", "6", *cmd]
            env = {
                **baseenv,
                "CUDA_VISIBLE_DEVICES": gpu or "",
                "HAMI_V4_CPUS": ",".join(map(str, group)),
            }
            with (folder / log).open("ab") as f:
                return subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)

        def run_child(task):
            p = child(task, task + ".log")
            if p.wait() != 0:
                raise ValueError("Blender " + task + " 未完成，请查看 " + str(folder / (task + ".log")))

        if not (folder / "editable.blend").is_file():
            progress("生成 14,500 镜动画与塔顶热图")
            run_child("build")
        if stopped():
            return job
        progress("重新打开 Blender 工程，复核动作前后镜面法向和盐温")
        run_child("verify")
        status(
            folder,
            blend_sha256=signature(folder / "editable.blend"),
            clock_sha256=signature(folder / "clock.json"),
        )
        main = folder / "raw"
        main.mkdir(exist_ok=True)
        todo = []
        for i in range(1, len(clock) + 1):
            p = main / f"{i:06}.png"
            if p.is_file():
                try:
                    with Image.open(p) as im:
                        if im.size != (cfg["width"], cfg["width"] * 9 // 16):
                            raise ValueError("尺寸变化")
                        im.verify()
                    continue
                except (ValueError, SyntaxError, OSError):
                    p.unlink()
            todo.append(i)
        if todo:
            devices = gpu_list()
            total_ram, mem = memory_budget()
            reserve = reserve_gib(total_ram)
            max_gpu = render_capacity(video, total_ram, mem)
            devices = devices[: min(len(todo), max_gpu)] or [None]
            report = {
                "gpus": devices,
                "cores": video,
                "reserve_gib": reserve,
                "available_gib": mem,
                "min_available_gib": mem,
                "effective_limit_gib": total_ram,
                "max_workers": max_gpu,
                "initial_pending": len(todo),
                "started": datetime.now().astimezone().isoformat(),
            }
            write(folder / "resources.json", report)
            status(
                folder,
                gpu_count=sum(x is not None for x in devices),
                cpu_slots=len(video),
                reserve_gib=reserve,
            )
            procs = []
            try:
                for i, gpu in enumerate(devices):
                    ensure_capacity(folder, 4.0)
                    path = folder / f"worker-{i}.txt"
                    path.write_text(",".join(map(str, todo[i :: len(devices)])))
                    args = ["--list", path.name, "--index", str(i)]
                    if gpu is None:
                        args += ["--cpu"]
                    procs.append(child("render", f"worker-{i}.log", args, gpu, i))
                while any(p.poll() is None for p in procs):
                    count = len(list(main.glob("??????.png")))
                    progress(f"Blender · {count} / {len(clock)} 帧 · {len(devices)} 个独立渲染进程")
                    # A sudden drop calls for a cooperative stop, not an aborted partial frame.
                    available = memory_budget()[1]
                    if available is not None:
                        low = report["min_available_gib"]
                        report["min_available_gib"] = (
                            min(low, available) if low is not None else available
                        )
                        if available < reserve + 3:
                            (folder / ".pause").touch()
                            report["auto_pause"] = "内存接近预留值"
                    if shutil.disk_usage(folder).free < 1.5 * 2**30:
                        (folder / ".pause").touch()
                        report["auto_pause"] = "剩余磁盘空间不足"
                    time.sleep(3.0)
                if stopped():
                    if report.get("auto_pause"):
                        status(folder, message=report["auto_pause"] + "，已暂停并保留完成帧")
                    return job
                if any(p.returncode for p in procs):
                    raise RuntimeError("Blender 子任务未完成，已保留成帧，可断点续渲")
            finally:
                for p in procs:
                    if p.poll() is None:
                        p.terminate()
                        try:
                            p.wait(timeout=12)
                        except subprocess.TimeoutExpired:
                            p.kill()
                            p.wait()
                report["finished"] = datetime.now().astimezone().isoformat()
                write(folder / "resources.json", report)
        if stopped():
            return job
        if not all((main / f"{i:06}.png").exists() for i in range(1, len(clock) + 1)):
            raise ValueError("帧序列有缺失")
        progress("合成工程版与脱敏展示版")
        from .compose import encode

        if cfg["style"] == "story":
            from .refine import check, saved

            review = saved(id_, scene.signature)
            if review is None:
                progress("固定已执行镜单进行加密复核")
                review = check(id_, progress, expected=scene.signature)
            status(folder, refinement_seal=review["seal"])
            cfg = dict(cfg, refinement=review["stats"], samples_grid=review["records"])
        encode(scene, folder, clock, cfg, progress)
        if stopped():
            return job
        digests = {k: signature(folder / k) for k in EXPORTS}
        status(folder, status="完成", message="已验签并完成两版视频", files=digests)
        return job
    except MemoryError as exc:
        status(folder, status="已暂停", message=str(exc))
        return job
    except Exception as exc:
        status(folder, status="失败", message=str(exc))
        raise
