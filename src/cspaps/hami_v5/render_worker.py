"""Build a signed Blender scene, run representative samples or encode a film."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from ..hami_v3.common import csv_out, sha
from ..hami_v4.exchange import load_scene
from ..hami_v4.movie import gpu_list, render_slot
from ..hami_v4.resources import ensure_capacity, memory_budget, render_capacity, reserve_gib
from ..hami_v4.shots import frames
from ..hami_v4.spec import ROOT, clean, digest, read, write
from .replay import read_capture
from .studio import atomic, stamp
from . import film_budget, film_layers, photography
from .film_options import limits, pipeline
from ..hami_v4.exchange import decoded

BLENDER = ROOT / "scripts/hami_v4_blender.py"



def child(folder, task, cores, env, log, params=()):
    args = [str(env["HAMI_BLENDER_PYTHON"]), "-u", str(BLENDER), task, str(folder), *params]
    args = (["taskset", "-c", ",".join(map(str, cores)), *args] if shutil.which("taskset") else args)
    with log.open("ab") as handle:
        return subprocess.Popen(args, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)


def blocking(folder, task, cores, env, timeout, report):
    proc = child(folder, task, cores, env, folder / (task + ".log"))
    try:
        end_at = time.monotonic() + timeout
        while proc.poll() is None and time.monotonic() < end_at:
            film_budget.process_peaks(report, [proc])
            time.sleep(.45)
        if proc.wait(timeout=max(0., end_at-time.monotonic())) != 0:
            raise RuntimeError("Blender " + task + " 未通过，细节见本地日志")
    except subprocess.TimeoutExpired as exc:
        proc.terminate()
        try:
            proc.wait(timeout=7)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        raise RuntimeError("Blender 工程构建或验证超过作业预算") from exc


def audit_request(where):
    protected = read(where / "request.json")
    seal = protected.pop("seal")
    if digest(protected) != seal or protected["request"] != where.name:
        raise ValueError("渲染请求摘要不匹配")
    task = protected["task"]
    if task.get("visual_terrain_sha") and sha(where / "terrain.json") != task["visual_terrain_sha"]:
        raise ValueError("本作业的远景地形摘要不匹配")
    loader = read_capture if task.get("recording") else load_scene
    scene = loader(task["root"], task["id"], task["sha"])
    if task["sha"] != scene.signature:
        raise ValueError("渲染输入不属于当前仿真")
    if task.get("pipeline") != pipeline(scene):
        raise ValueError("材质、渲染环境或设备出现变化，请重新实测样帧")
    return protected, task, scene


def pause(folder, reason):
    stopped = (folder / ".stop").exists()
    stamp(folder, state="stopped" if stopped else "paused",
          message=("已停止" if stopped else reason) + "，已保留完整帧和时钟")


def render(folder, protected, task, scene, env, cores, requested, probes, report, started):
    peak = folder / "resources.json"
    devices = gpu_list()
    free_total, available = memory_budget()
    k = min(len(requested), render_capacity(cores, free_total, available))
    # CPU fallback uses at most two pairs. Faster than a single Blender
    # process with unrestricted TBB and less disruptive to the host.
    choices = devices[:min(k, len(cores)//2 or 1)]
    if not choices:
        choices = [None] * min(k, max(1,min(len(cores) // 2, 2)))
        report["fallback"] = True
    if not probes and sorted(map(str, choices)) != sorted(map(str, task["probeDevices"])):
        raise ValueError("空闲设备或实际并发与样帧不同，请释放同批设备后重试或重测样帧")
    report["active"] = choices
    prefix = "probe" if probes else "frame"

    def launch(pool, missing):
        processes = []
        for i, gpu in enumerate(pool):
            indices = missing[i::len(pool)]
            if not indices:
                continue
            filename = folder / f"{prefix}-worker-{i}.txt"
            filename.write_text(",".join(map(str, indices)), encoding="ascii")
            opts = ("--list", filename.name, "--index", str(i), *(("--cpu",) if gpu is None else ()))
            lanes = [cores[i % len(cores)], cores[(i + 1) % len(cores)]]
            if len(cores) > 2:
                lanes = [cores[(2*i)%len(cores)], cores[(2*i+1)%len(cores)]]
            args = dict(env, CUDA_VISIBLE_DEVICES=gpu or "", HAMI_V4_CPUS=",".join(map(str, sorted(set(lanes)))))
            log = folder / f"{prefix}-{i}.log"
            p = child(folder, "render", sorted(set(lanes)), args, log, opts)
            processes.append((p, log, gpu))
        report.setdefault("launches", []).append(dict(devices=[g for _,_,g in processes], frames=len(missing)))
        atomic(peak, report)
        try:
            while any(p.poll() is None for p, _, _ in processes):
                film_budget.process_peaks(report, [p for p, _, _ in processes])
                cap, ram = memory_budget()
                if task.get("budgetSeconds") and time.monotonic() - started > task["budgetSeconds"]:
                    report["autoPause"] = "本轮达到时间限额，待续算"
                    (folder / ".pause").touch()
                if ram is not None:
                    report["minAvailableGiB"] = min(report["minAvailableGiB"], ram) if (
                        report["minAvailableGiB"] is not None) else ram
                if (ram is not None and ram < reserve_gib(cap) + 3) or shutil.disk_usage(folder).free < 2 * 2**30:
                    (folder / ".pause").touch()
                    report["autoPause"] = "触及主机内存或磁盘预留"
                count = sum((folder / "raw" / f"{j:06}.png").exists() for j in requested)
                engine = "限额 CPU 回退" if report["fallback"] else "Cycles GPU"
                stamp(folder, state="running", phase="render", progress=count, frames=len(requested),
                      message=f"{engine} · {count} / {len(requested)} 帧 · {len(processes)} 个隔离进程")
                time.sleep(.65)
            for p, _, _ in processes:
                p.wait()
            result = [p.returncode for p, _, _ in processes]
        finally:
            for p, _, _ in processes:
                if p.poll() is None:
                    p.terminate()
                    try:
                        p.wait(timeout=6)
                    except subprocess.TimeoutExpired:
                        p.kill()
                        p.wait()
            atomic(peak, report)
        return result

    origin = digest(protected)

    def missing():
        return [i for i in requested if not film_budget.complete(folder, i, task["width"], origin, repair=True)]

    pending = missing()
    report["resumedFrames"] = sorted(set(requested) - set(pending))
    codes = launch(choices[:len(pending)], pending) if pending else []
    pending = missing()
    if pending and any(g is not None for g in choices) and not (folder / ".pause").exists():
        if not probes:
            raise RuntimeError("实测 GPU 未完成全片，保留断点。请恢复设备或先用 CPU 重新实测")
        stamp(folder, message="GPU 渲染未完成，切换限额 CPU，完整重测样帧")
        report["fallback"] = True
        report["active"] = [None] * min(k, len(requested), max(1,min(len(cores)//2,2)))
        # Retain the failed attempt. Never mix CPU and GPU timings in a budget.
        previous = folder / ("gpu-attempt-" + str(time.time_ns()))
        previous.mkdir()
        for item in [folder/"raw", folder/"coverage", *folder.glob("probe-[0-9]*.log")]:
            if item.exists():
                item.rename(previous / item.name)
        codes = launch(report["active"], requested)
        pending = missing()
    if (folder / ".pause").exists():
        report["unmeasuredFrames"] = pending
        atomic(peak, report)
        pause(folder, report.get("autoPause", "当前渲染已暂停"))
        return False
    if pending or any(codes):
        raise RuntimeError("Blender 未生成完整成帧及受热面蒙版，细节见本地作业日志")
    return True


def main(folder):
    where = Path(folder).resolve()
    try:
        started = time.monotonic()
        protected, task, scene = audit_request(where)
        initial = read(where / "status.json")
        if initial["id"] != where.name or initial["sha"] != scene.signature:
            raise ValueError("队列与仿真摘要不一致")
        with render_slot(where.name):
            bp = Path(os.environ.get("HAMI_BLENDER_PYTHON", Path.home() / ".cache/cspaps-blender/bin/python"))
            if not bp.is_file():
                raise ValueError("缺少可用的 Blender Python 环境")
            if protected["mode"] == "film" and not all(shutil.which(k) for k in ("ffmpeg", "ffprobe")):
                raise ValueError("缺少 FFmpeg 或 ffprobe")
            width_multiplier = 9 / 16 * task["width"]**2
            full = task["duration"] * task["fps"]
            probes = protected["mode"] == "sample"
            # Disk is proportional to movie length. RAM holds only the current
            # frames and bounded scene data, so long clips have a separate check.
            ensure_capacity(where, 4.0)
            clock = frames(scene, task)
            rows = photography.samples(clock) if probes else clock
            clock_sha = digest(clean(clock))
            if not probes and task["probeClockSha"] != clock_sha:
                raise ValueError("成片逐帧时钟与已复核样帧不一致")
            composition = photography.review_path(scene, clock, decoded(scene.data["terrain"], "<f4"))
            write(where/"composition.json", dict(clockSha=clock_sha, shots=composition,
                                                layout=task["pipeline"]["locationSha"], total=len(clock)))
            if any(row["collisions"] for row in composition.values()):
                raise ValueError("预演发现相机穿地、靠近转心或撞塔，请调整路径并重新实测")
            saved = sum(file.stat().st_size for file in (where / "raw").glob("??????.png"))
            disk = 4 * 2**30 + len(rows) * width_multiplier * (10 if probes else 9)
            if shutil.disk_usage(where).free < max(4 * 2**30, disk-saved):
                stamp(where, state="paused", message="成帧与编码预留空间不足，已暂停")
                return 0
            env = {**os.environ, "HAMI_BLENDER_PYTHON": str(bp), "PYTHONNOUSERSITE": "1",
                   "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1",
                   "MKL_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""}
            cores = limits()
            # A V4 verify process only needs CPU. Its own resource limiter sees
            # the same bounded affinity licensed to the isolated worker.
            env["HAMI_V4_CPUS"] = ",".join(map(str, cores))
            if (where / "clock.json").is_file() and any((where / "raw").glob("??????.png")):
                if digest(read(where / "clock.json")) != digest(clean(rows)):
                    raise ValueError("机位或帧时钟发生变化，不能复用已有画面")
            write(where / "task.json", task)
            write(where / "clock.json", rows)
            csv_out(where / "frames.csv", clean(clock))
            report = dict(cores=cores, active=[], minAvailableGiB=None, source=scene.signature, fallback=False,
                          clockSha=clock_sha, pipeline=task["pipeline"], width=task["width"],
                          requested=len(rows), full=full, reserveDiskGiB=disk/2**30)
            count = len(scene.xyz)
            for phase, label in (("build", f"构建带归档摘要的 {count:,} 镜 Blender 场景"),
                                 ("verify", "从磁盘重开工程，核对镜位、朝向、受热面与时钟")):
                if (where / ".pause").exists():
                    pause(where, "等待继续")
                    return 0
                stamp(where, phase=phase, message=label, frames=len(rows))
                start = time.monotonic()
                blocking(where, phase, cores, env, 1200, report)
                report[phase + "Seconds"] = time.monotonic() - start
                atomic(where/"resources.json", report)
            requested = list(range(1, len(rows)+1))
            start = time.monotonic()
            if not render(where, protected, task, scene, env, cores, requested, probes, report, started):
                return 0
            report["renderSeconds"] = time.monotonic() - start
            times, _, report["backend"] = film_budget.timings(where, probes)
            report["timings"] = times
            report["frames"] = {str(r["frame"]): dict(
                png=sha(where/"raw"/f"{r['frame']:06}.png"),
                coverage=sha(where/"coverage"/f"screen-{r['frame']:06}.png")) for r in rows}

            def overlay(image, scene, row):
                return film_layers.engineering(image, scene, row, task, where)

            start = time.monotonic()
            names = ["storyboard.jpg", "editable.blend", "frames.csv", "blender_check.json", "composition.json",
                     "resources.json", "blender-layout.csv"]
            summary = {}
            if probes:
                stamp(where, phase="encoding", message="生成全组原尺寸样帧、逐帧耗时与双版本编码估计")
                records = film_layers.sheet(where, rows, scene, task, times)
                csv_out(where/"sample-clock.csv", clean(rows))
                shutil.copyfile(where / records[0]["name"], where / "preview.png")
                cost = film_budget.encode_probe(where, scene, rows, task, overlay)
                summary["budget"] = film_budget.budget(where, protected, rows, clock, report, records, cost)
                report["budget"] = summary["budget"]
                names += ["preview.png", "sample-clock.csv", *[r["name"] for r in records]]
                message = "实测样帧与镜位复核完成"
            else:
                from ..hami_v4.compose import encode
                stamp(where, phase="encoding", message="编码工程版与展示版")
                encode(scene, where, rows, task, lambda label: stamp(where, message=label),
                       engineering_overlay=overlay)
                if (where/".pause").exists():
                    pause(where, "已暂停编码")
                    return 0
                names += ["engineering.mp4", "show.mp4", "probe.json"]
                summary["groundDni"] = True
                message = "双版本影片已绑定同一基础帧和仿真摘要"
            report["postSeconds"] = time.monotonic()-start
            report["totalSeconds"] = time.monotonic()-started
            atomic(where/"resources.json", report)
            stamp(where, state="complete", phase="complete", message=message, progress=len(rows), frames=len(rows),
                  elapsed=report["totalSeconds"], files={n:sha(where/n) for n in names}, **summary)
            return 0
    except MemoryError as exc:
        stamp(where, state="paused", message=str(exc))
        return 0
    except Exception as exc:
        stamp(where, state="failed", message=str(exc))
        raise


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
