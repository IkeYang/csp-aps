"""Measured job costs and restart validation. No extrapolation across quality tiers."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from .assets import frame_seal

STAMP = re.compile(r"^APS_FRAME (\d+) (\d+\.\d+)", re.M)


def process_peaks(report, processes):
    """Sample our workers only. A sampled total is a lower bound on transient peaks."""
    pids = {p.pid for p in processes if p.poll() is None}
    pids.add(os.getpid())
    rss = []
    for pid in pids:
        try:
            status = Path(f"/proc/{pid}/status").read_text()
            match = re.search(r"^VmRSS:\s*(\d+)", status, re.M)
            if match:
                rss.append(int(match[1]) / 1024)
        except OSError:
            pass
    if rss:
        report["peakRssMiB"] = max(report.get("peakRssMiB", 0), sum(rss))
    report["resourceSamples"] = report.get("resourceSamples", 0) + 1
    if not shutil.which("nvidia-smi"):
        return
    try:
        use = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,gpu_bus_id,used_memory", "--format=csv,noheader,nounits"],
            text=True,
            timeout=1,
            stderr=subprocess.DEVNULL,
        )
        now = defaultdict(int)
        for line in use.splitlines():
            pid, bus, mib = map(str.strip, line.split(","))
            if int(pid) in pids and mib.isnumeric():
                now[bus] += int(mib)
        for key, memory in now.items():
            peaks = report.setdefault("peakGpuMiB", {})
            peaks[key] = max(peaks.get(key, 0), memory)
    except (ValueError, OSError, subprocess.SubprocessError):
        pass


def timings(folder, probes):
    prefix = "probe" if probes else "frame"
    result, starts, backends = {}, [], set()
    for file in sorted(folder.glob(f"{prefix}-[0-9]*.log")):
        data = file.read_text(encoding="utf-8", errors="ignore")
        chunks = re.split(r"^APS_DEVICE ", data, flags=re.M)
        for i, sub in enumerate(chunks):
            matches = STAMP.findall(sub)
            if not matches:
                continue
            if i:
                backends.add(sub.splitlines()[0])
            starts.append(int(matches[0][0]))
            for frame, elapsed in matches:
                result[int(frame)] = float(elapsed)
    return result, starts, sorted(backends)


def complete(folder, frame, width, origin, *, repair=False):
    """Atomic PNGs are reusable only with a matching receiver mask."""
    paths = (folder / "raw" / f"{frame:06}.png", folder / "coverage" / f"screen-{frame:06}.png")
    seal = folder / "raw" / f"{frame:06}.sha256"
    try:
        if seal.read_text(encoding="ascii") != frame_seal(folder, frame, origin):
            raise ValueError("基础帧或蒙版与本次请求不匹配")
        for i, path in enumerate(paths):
            with Image.open(path) as im:
                if im.size != (width, width * 9 // 16) or (i and im.mode != "L"):
                    raise ValueError("尺寸或通道不符")
                im.verify()
    except (OSError, ValueError, SyntaxError):
        if repair:
            for path in (*paths, seal):
                path.unlink(missing_ok=True)
        return False
    return True


def encode_probe(folder, scene, rows, task, overlay):
    """Time both 1:1 composite and H.264 pipelines on actual representative frames.

    Output is discarded locally. AAC, muxing and network transfers are not measured.
    """
    if not shutil.which("ffmpeg"):
        return None
    from ..hami_v4.compose import film_frame

    begin = time.monotonic()
    width = task["width"]
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-video_size",
        f"{width}x{width * 9 // 16}",
        "-framerate",
        str(task["fps"]),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-preset",
        "fast",
        "-threads",
        "2",
        "-pix_fmt",
        "yuv420p",
        "-f",
        "null",
        "-",
    ]
    children = []
    try:
        for _ in range(2):
            children.append(subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL))
        for i in range(len(rows)):
            images = film_frame(scene, folder, rows, task, i, engineering_overlay=overlay)
            for p, im in zip(children, images):
                p.stdin.write(im.tobytes())
        for p in children:
            p.stdin.close()
        if any(p.wait(timeout=90) for p in children):
            raise RuntimeError("双版本编码计时失败")
    finally:
        for p in children:
            if p.poll() is None:
                p.kill()
                p.wait()
    return time.monotonic() - begin


def describe(samples):
    return dict(
        n=len(samples), p50=float(np.median(samples)), p95=float(np.percentile(samples, 95)), max=max(samples)
    )


def budget(folder, spec, rows, full, report, records, encode_time):
    task = spec["task"]
    times, warm, backends = timings(folder, True)
    requested = set(range(1, len(rows) + 1))
    if set(times) != requested:
        raise ValueError("样帧计时不完整，不能借用其他任务的预算")
    by_cam = defaultdict(list)
    by_shot = defaultdict(list)
    cold = [times[i] for i in warm]
    for r in rows:
        t = times[r["frame"]]
        by_cam[r["camera"]].append(t)
        by_shot[r["shot"]].append(t)
    demand = Counter(r["shot"] for r in full)
    covered = set(demand) & set(by_shot)
    shots = {k: describe(by_shot[k]) for k in covered}
    missing = sorted(set(demand) - covered)
    workers = max(len(report["active"]), 1)
    fixed = report["buildSeconds"] + report["verifySeconds"]
    # A worker pays cold start only once. Recreate the actual round-robin
    # assignment, including the uneven last batch, not an average worker.
    steady = defaultdict(list)
    for r in rows:
        if r["frame"] not in warm:
            steady[r["shot"]].append(times[r["frame"]])
    cold_only = sorted(covered - set(steady))
    costs = {k: describe(steady[k]) if steady[k] else shots[k] for k in covered}
    warmup = max(cold, default=0.0)

    def critical_path(percentile):
        wall = np.zeros(workers)
        for i, r in enumerate(full):
            if r["shot"] not in covered:
                continue
            frame = costs[r["shot"]][percentile]
            wall[i % workers] += max(frame, warmup) if i < workers else frame
        return float(wall.max())

    estimate = critical_path("p50")
    high = critical_path("p95")
    codec = (encode_time or 0.0) * len(full) / len(rows)
    base = fixed + codec
    disk = sum((folder / name).stat().st_size for name in ("editable.blend", "clock.json", "frames.csv"))
    raw = sum(p.stat().st_size for name in ("raw", "coverage") for p in (folder / name).glob("*.png"))
    policy = "按实测并行数轮流派帧，取最长进程时间。每个进程首帧计一次预热，其后取各段非首帧中位数至 P95。编码计时含双画面合成与 H.264，不含 AAC 与封装。"
    if cold_only:
        policy += "部分镜段只有启动帧，保守沿用其耗时。"
    if any(g["n"] < 4 for g in costs.values()):
        policy += "部分镜段不足 4 帧，区间仅供排程。"
    if encode_time is None:
        policy += "未测编码，不可提交成片。"
    return dict(
        case=spec["case"],
        branch=task["branch"],
        style=task["style"],
        quality=spec["quality"],
        **describe(list(times.values())),
        samples=[times[k] for k in sorted(times)],
        warmup=cold,
        byCamera={key: describe(v) for key, v in by_cam.items()},
        byShot=shots,
        steadyOrFallback=costs,
        coldOnly=cold_only,
        devices=report["active"],
        backend=backends,
        workers=workers,
        clockSha=report["clockSha"],
        fullFrames=len(full),
        unmeasured=missing,
        estimatedSeconds=base + estimate,
        upperSeconds=max(base + estimate, fixed + high + codec * 1.25),
        encodingMeasuredSeconds=encode_time,
        encodingEstimateSeconds=codec if encode_time else None,
        peakRssMiB=report.get("peakRssMiB"),
        peakGpuMiB=report.get("peakGpuMiB"),
        buildSeconds=fixed,
        fallback=report["fallback"],
        samplesDetail=records,
        diskGiB=(disk + raw * len(full) / len(rows) * 1.25) / 2**30,
        method=policy,
    )
