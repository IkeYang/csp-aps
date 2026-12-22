"""Recompose the internal comparison cut from local signed Hami V4 files. Run in the source checkout."""

import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from collections import deque

import numpy as np
from PIL import Image
from cspaps.hami_v4.resources import ensure_capacity, memory_budget, pools
from cspaps.hami_v4.spec import sha
from cspaps.hami_v4.compose import soundtrack

from evidence import DEMO, FPS, HALT, LENGTH, NOTE, OUT, TITLES, VAL, Results, check, VERSIONS
from cut import Cut

NAME = "云散之前-同云对照"
AUDIT = VAL / "briefing"


def safe_start():
    if hasattr(os, "sched_getaffinity"):
        current = sorted(os.sched_getaffinity(0))
        _, seats = pools(current)
        if len(current) > 6:
            os.sched_setaffinity(0, seats)
        os.nice(7)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[k] = "1"
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("缺少 FFmpeg 或 ffprobe")
    ensure_capacity(OUT, 2)
    DEMO.mkdir(exist_ok=True, parents=True)
    AUDIT.mkdir(exist_ok=True, parents=True)


def write(path, d):
    path.write_text(json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def chapters(path):
    markers = [";FFMETADATA1", "title=云散之前 · 同云对照", "artist=哈密一期 APS", "comment=" + NOTE]
    for (a, name), (b, _) in zip(TITLES, TITLES[1:] + [(LENGTH, None)]):
        markers += [
            "[CHAPTER]",
            "TIMEBASE=1/24",
            "START=" + str(round(a * FPS)),
            "END=" + str(round(b * FPS)),
            "title=" + name,
        ]
    path.write_text("\n".join(markers) + "\n", encoding="utf8")


def encode(folder, r):
    c = Cut(r)
    chapters(folder / "chapters.txt")
    soundtrack(folder / "score.wav", LENGTH)
    clip = folder / (NAME + ".mp4")
    cmd = [
        "ffmpeg",
        "-v",
        "warning",
        "-nostdin",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x1080",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-i",
        str(folder / "score.wav"),
        "-i",
        str(folder / "chapters.txt"),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-map_metadata",
        "2",
        "-map_chapters",
        "2",
        "-filter_threads",
        "1",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-c:v",
        "libx264",
        "-threads:v",
        "3",
        "-preset",
        "fast",
        "-crf",
        "16",
        "-g",
        "48",
        "-pix_fmt",
        "yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-c:a",
        "aac",
        "-b:a",
        "224k",
        "-ar",
        "48000",
        "-movflags",
        "+faststart",
        str(clip),
    ]
    minmem = memory_budget()[1]
    recorded = {}
    begin = time.monotonic()
    board = Image.new("RGB", (1920, 1080))
    moments = (
        67,
        202,
        305,
        476,
        650,
        731,
        921,
        1032,
        1145,
        HALT + 70,
        HALT + 159,
        1551,
        1707,
        1978,
        2201,
        2350,
    )
    # The raw PNGs are kept outside the demo. Hash exactly those used by this edit.
    for event in r.log:
        if "raw" in event:
            for n in (event["raw"], event["hold_raw"]):
                if n:
                    path = r.image_path(event["case"], n)
                    recorded[path.relative_to(OUT).as_posix()] = path
    rawhash = hashlib.sha256()
    for k, p in sorted(recorded.items()):
        s = sha(p)
        rawhash.update(f"{s}  {k}\n".encode())
        recorded[k] = s
    write(AUDIT / "raw_frames.json", recorded)
    thumb = []
    with (AUDIT / "encode.log").open("w") as log, sp.Popen(cmd, stdin=sp.PIPE, stderr=log) as proc:
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                queue = deque()
                total = LENGTH * FPS
                for j in range(total + 4):
                    if j < total:
                        queue.append(pool.submit(c.render, j))
                    if j < 4:
                        continue
                    i = j - 4
                    f = queue.popleft().result()
                    if i % 120 == 0:
                        ensure_capacity(OUT, 1)
                        mem = memory_budget()[1]
                        minmem = mem if minmem is None else min(mem or minmem, minmem)
                        print(
                            f"{i}/{total}   {time.monotonic() - begin:.1f} s   可用 {mem:.2f} GiB",
                            flush=True,
                        )
                    if i in moments:
                        ix = moments.index(i)
                        board.paste(
                            f.resize((480, 270), Image.Resampling.LANCZOS), (ix % 4 * 480, ix // 4 * 270)
                        )
                        f.save(AUDIT / f"{i:04d}.jpg", quality=96)
                        if i == 67:
                            f.save(folder / "poster.jpg", quality=95)
                    thumb.append(np.asarray(f.resize((96, 54), Image.Resampling.BOX)))
                    proc.stdin.write(f.tobytes())
        finally:
            proc.stdin.close()
        check(proc.wait() == 0, "编码失败，请检查 encode.log")
    board.save(folder / "分镜.jpg", quality=95)
    np.save(AUDIT / "reference.npy", np.array(thumb), allow_pickle=False)
    print("影片完成，逐帧解码比对", flush=True)
    verify(clip, np.array(thumb))
    with (folder / "时钟.csv").open("w", encoding="utf-8-sig", newline="") as out:
        wr = csv.DictWriter(out, fieldnames=r.log[0].keys())
        wr.writeheader()
        wr.writerows(r.log)
    body = dict(
        title=NAME,
        notice=NOTE,
        runs=VERSIONS,
        source_hashes=r.filehashes,
        scenes=r.sigs,
        sources=len(recorded),
        raw_sha256=rawhash.hexdigest(),
        cell=r.location,
        output=sha(clip),
        frames=total,
        rate=FPS,
        seconds=LENGTH,
        shared_inputs=True,
        inputs_differ=["pump", "up", "down", "pump_delay"],
        times=dict(issue=75, effect=83, hold_cross_s=r.cross, cell_s=112, relief_s=158),
        gains=dict(case="B", min_online=r.more, abs_mwh_th=r.gain, comparison="conservative"),
        resources=dict(
            cpus=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            min_free_gib=minmem,
            build_s=round(time.monotonic() - begin, 3),
        ),
    )
    write(folder / "来源.json", body)
    for file in folder.iterdir():
        if file.suffix in {".mp4", ".jpg", ".csv", ".json"}:
            file.replace(DEMO / file.name)


def verify(clip, expected):
    meta = json.loads(
        sp.check_output(
            ["ffprobe", "-v", "error", "-of", "json", "-show_chapters", "-show_streams", str(clip)]
        )
    )
    v = next(x for x in meta["streams"] if x["codec_type"] == "video")
    a = next(x for x in meta["streams"] if x["codec_type"] == "audio")
    total = LENGTH * FPS
    check(
        (v["width"], v["height"], v["codec_name"], v["avg_frame_rate"], int(v["nb_frames"]))
        == (1920, 1080, "h264", "24/1", total),
        "视频规格不匹配",
    )
    check(
        abs(float(v["duration"]) - LENGTH) < 0.001
        and abs(float(a["duration"]) - LENGTH) < 0.05
        and a["channels"] == 2
        and a["codec_name"] == "aac",
        "音轨不同步",
    )
    check([k["tags"]["title"] for k in meta["chapters"]] == [b for a, b in TITLES], "章节不一致")
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-threads",
        "2",
        "-i",
        str(clip),
        "-filter_threads",
        "1",
        "-map",
        "0:v:0",
        "-vf",
        "scale=96:54:flags=area",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    raw = np.frombuffer(sp.check_output(cmd), np.uint8).reshape((-1, 54, 96, 3))
    check(len(raw) == len(expected) == total, "逐帧计数错误")
    errors = np.mean(np.abs(raw.astype(np.int16) - expected), axis=(1, 2, 3))
    check(errors.max() < 5, "输出帧与对应源画面不匹配")
    audio = np.frombuffer(
        sp.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-xerror",
                "-threads",
                "1",
                "-i",
                str(clip),
                "-map",
                "0:a:0",
                "-f",
                "s16le",
                "pipe:1",
            ]
        ),
        "<i2",
    ).reshape(-1, 2)
    check(
        abs(len(audio) / 48000 - LENGTH) < 0.05 and 8000 < np.abs(audio.astype(np.int32)).max() < 32767,
        "音频解码或电平错误",
    )
    write(
        AUDIT / "verified.json",
        dict(
            passed=True,
            file=clip.name,
            sha=sha(clip),
            frames=len(raw),
            duration=LENGTH,
            xml_chapters=len(meta["chapters"]),
            decoded_audio_samples=len(audio),
            peak_sample=int(np.max(np.abs(audio))),
            mean_rgb_error=float(errors.mean()),
            worst_frame_rgb_error=float(errors.max()),
            error_sample_size=[96, 54],
            worst_frame=int(errors.argmax() + 1),
        ),
    )
    print("逐帧比对通过", len(raw), float(errors.max()), flush=True)


if __name__ == "__main__":
    safe_start()
    with tempfile.TemporaryDirectory(prefix=".brief-", dir=DEMO.parent) as tmp:
        encode(Path(tmp), Results())
