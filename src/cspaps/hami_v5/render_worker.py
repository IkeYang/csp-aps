"""Build a signed Blender scene, run representative samples or encode a film."""

from __future__ import annotations

import os
import re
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

BLENDER = ROOT / "scripts/hami_v4_blender.py"
STAMP = re.compile(r"APS_FRAME (\d+) (\d+\.\d+)")


def limits():
    # Device workers use pairs within this set. Prefer the middle cores,
    # leaving the first and last quarters available to other workloads.
    cores = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(os.cpu_count() or 1))
    if len(cores) >= 8:
        start = len(cores) // 3
        return cores[start:start+min(len(cores)//4, 6)]
    return cores[:max(1, len(cores)//2)]


def child(folder, task, cores, env, log, params=()):
    args = [str(env["HAMI_BLENDER_PYTHON"]), "-u", str(BLENDER), task, str(folder), *params]
    args = (["taskset", "-c", ",".join(map(str, cores)), *args] if shutil.which("taskset") else args)
    with log.open("ab") as handle:
        return subprocess.Popen(args, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)


def blocking(folder, task, cores, env, timeout):
    proc = child(folder, task, cores, env, folder / (task + ".log"))
    try:
        if proc.wait(timeout=timeout) != 0:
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
    return protected, task, scene


def render(folder, protected, task, scene, env, cores, requested, probes):
    peak = folder / "resources.json"
    report = dict(cores=cores, active=[], minAvailableGiB=None, source=scene.signature, fallback=False)
    devices = gpu_list()
    free_total, available = memory_budget()
    k = min(len(requested), render_capacity(cores, free_total, available))
    # CPU fallback uses at most two pairs. Faster than a single Blender
    # process with unrestricted TBB and less disruptive to the host.
    choices = devices[:min(k, len(cores)//2 or 1)]
    if not choices:
        choices = [None] * min(k, max(1,min(len(cores) // 2, 2)))
        report["fallback"] = True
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
        report["active"] = [g for _,_,g in processes]
        atomic(peak, report)
        try:
            while any(p.poll() is None for p, _, _ in processes):
                cap, ram = memory_budget()
                if ram is not None:
                    report["minAvailableGiB"] = min(report["minAvailableGiB"], ram) if (
                        report["minAvailableGiB"] is not None) else ram
                if (ram is not None and ram < reserve_gib(cap) + 3) or shutil.disk_usage(folder).free < 2 * 2**30:
                    (folder / ".pause").touch()
                    report["autoPause"] = "触及主机内存或磁盘预留"
                count = sum((folder / "raw" / f"{j:06}.png").exists() for j in requested)
                stamp(folder, state="running", phase="render", progress=count, frames=len(requested),
                      message=f"Cycles · {count} / {len(requested)} 帧 · {len(processes)} 个隔离进程")
                time.sleep(2)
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
        elapsed = []
        for _, log, _ in processes:
            elapsed.extend(float(t) for _, t in STAMP.findall(log.read_text(encoding="utf-8", errors="ignore")))
        return result, elapsed, len(processes)

    pending = [i for i in requested if not (folder / "raw" / f"{i:06}.png").is_file()]
    codes, elapsed, workers = launch(choices[:len(pending)], pending) if pending else ([], [], len(choices))
    pending = [i for i in requested if not (folder / "raw" / f"{i:06}.png").is_file()]
    if pending and any(g is not None for g in choices) and not (folder / ".pause").exists():
        stamp(folder, message="GPU 渲染未完成，切换限额 CPU")
        report["fallback"] = True
        codes, seconds, workers = launch([None] * min(k,len(pending),max(1,min(len(cores)//2,2))), pending)
        elapsed.extend(seconds)
        pending = [i for i in pending if not (folder / "raw" / f"{i:06}.png").is_file()]
    if (folder / ".pause").exists():
        stamp(folder, state="paused", message=report.get("autoPause", "当前渲染已暂停") + "，已保留成帧")
        return None, workers
    if pending or any(codes):
        raise RuntimeError("Blender 未生成完整成帧，细节见本地作业日志")
    return elapsed, workers


def main(folder):
    import statistics
    where = Path(folder).resolve()
    try:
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
            saved = sum(file.stat().st_size for file in (where / "raw").glob("??????.png"))
            disk = 4 * 2**30 + (10 if probes else full) * width_multiplier * 4 * (2 if not probes else 1)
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
            rows = frames(scene, task)
            if probes:
                # A cloud volume, the tower and a close mirror can have very
                # different render costs. Sample all selected camera passes.
                centers = {}
                for i, row in enumerate(rows):
                    scene_span = centers.setdefault(row["shot"], [i, i])
                    scene_span[1] = i
                spans = list(centers.values())
                sampled_spans = [spans[round(i * (len(spans)-1) / 7)] for i in range(8)] if len(spans) > 8 else spans
                representative = [(a + b) // 2 for a, b in sampled_spans]
                ix = sorted({0, *representative, len(rows)-1})
                rows = [dict(rows[i], frame=j+1, probeSourceFrame=i+1) for j,i in enumerate(ix)]
            if (where / "clock.json").is_file() and any((where / "raw").glob("??????.png")):
                if digest(read(where / "clock.json")) != digest(clean(rows)):
                    raise ValueError("机位或帧时钟发生变化，不能复用已有画面")
            write(where / "task.json", task)
            write(where / "clock.json", rows)
            csv_out(where / "frames.csv", clean(rows))
            stamp(where, phase="build", message="构建带归档摘要的 14,500 镜 Blender 场景", frames=len(rows))
            blocking(where, "build", cores, env, 1200)
            stamp(where, message="重开 .blend 核对姿态、热图与逐帧时钟")
            blocking(where, "verify", cores, env, 1200)
            requested = list(range(1,len(rows)+1))
            samples, workers = render(where, protected, task, scene, env, cores, requested, probes)
            if samples is None:
                return 0
            if probes:
                if not samples:
                    raise ValueError("未获取样帧耗时")
                shutil.copyfile(where / "raw/000001.png", where / "preview.png")
                budget = dict(case=protected["case"], branch=task["branch"], style=task["style"],
                              quality=protected["quality"], p50=statistics.median(samples), samples=samples,
                              workers=workers, estimatedSeconds=full * statistics.median(samples) / workers,
                              fullFrames=full)
                names=("preview.png","editable.blend","frames.csv","blender_check.json")
                stamp(where, state="complete", progress=len(rows), frames=len(rows), budget=budget,
                      message="代表性样帧及姿态复核完成", files={n:sha(where/n) for n in names})
            else:
                stamp(where, phase="encoding", message="正在编码工程版与脱敏画面版")
                from ..hami_v4.compose import encode
                from .film_dni import draw_ground
                encode(scene, where, rows, task, lambda label: stamp(where, message=label),
                       engineering_overlay=draw_ground)
                names=("engineering.mp4","show.mp4","storyboard.jpg","editable.blend","frames.csv","blender_check.json")
                stamp(where,state="complete", message="成片已绑定仿真摘要和帧时钟", progress=len(rows), frames=len(rows),
                      groundDni=True, files={n:sha(where/n) for n in names})
            return 0
    except MemoryError as exc:
        stamp(where, state="paused", message=str(exc))
        return 0
    except Exception as exc:
        stamp(where, state="failed", message=str(exc))
        raise


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
