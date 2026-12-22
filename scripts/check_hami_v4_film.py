"""Validate the released films against sealed optical and thermal samples, and decode both edits."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from fractions import Fraction

from package_hami_v4 import SPEC, VALID, need, pin

from cspaps.hami_v4.archive import folder_for
from cspaps.hami_v4.compose import camera_pixel
from cspaps.hami_v4.exchange import load_scene
from cspaps.hami_v4.movie import details, path_for, playback, signature
from cspaps.hami_v4.refine import saved
from cspaps.hami_v4.resources import limit
from cspaps.hami_v4.spec import NOTE, read, write


def decode(media, status):
    data = json.loads(
        subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(media)])
    )
    (video,) = (t for t in data["streams"] if t["codec_type"] == "video")
    (audio,) = (t for t in data["streams"] if t["codec_type"] == "audio")
    n = status["fps"] * status["duration"]
    need(
        video["codec_name"] == "h264"
        and video["width"] == status["width"]
        and video["height"] * 16 == video["width"] * 9
        and video["pix_fmt"] == "yuv420p"
        and Fraction(video["avg_frame_rate"]) == status["fps"]
        and int(video["nb_frames"]) == n
        and abs(float(video["duration"]) - status["duration"]) < 0.001
        and audio["codec_name"] == "aac"
        and abs(float(audio["duration"]) - status["duration"]) < 0.06,
        "编码、时长或帧率不符",
    )
    log = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-xerror",
            "-v",
            "error",
            "-threads",
            "2",
            "-i",
            str(media),
            "-map",
            "0:v",
            "-map",
            "0:a",
            "-progress",
            "pipe:1",
            "-f",
            "null",
            "-",
        ],
        stdout=subprocess.PIPE,
        check=True,
        text=True,
    ).stdout
    frames = [int(line.partition("=")[2]) for line in log.splitlines() if line.startswith("frame=")]
    need(frames[-1] == n and "progress=end" in log, "解码后缺帧")
    return dict(
        width=video["width"],
        height=video["height"],
        fps=status["fps"],
        duration=status["duration"],
        decoded=frames[-1],
        codec=video["codec_name"],
        audio=audio["codec_name"],
        channels=audio["channels"],
        audio_s=float(audio["duration"]),
        sha=signature(media),
    )


def check(name):
    run = pin()[name]
    film = SPEC["films"][name]
    folder = path_for(run, film)
    status = details(run, film)
    ui = playback(run, film)
    clock = read(folder / "clock.json")
    scene = load_scene(folder_for(run), run, ui["sha"])
    need(all(signature(folder / k) == v for k, v in status["files"].items()), "影片附件摘要")
    if status.get("refinement_seal"):
        need(saved(run, ui["sha"])["seal"] == status["refinement_seal"], "步长复核不一致")
    error = 0.0
    times = {k: {row["t"]: row for row in v["frames"]} for k, v in scene.data["branches"].items()}
    for line in clock:
        row = times[line["branch"]][line["sim_s"]]
        pose = scene.data["controls"][str(row["action"])]
        need(
            line["action"] == row["action"]
            and line["online"] == pose["count"]
            and line["plan"] == pose["plan"],
            "影片镜单",
        )
        for v, ref in [
            (line["mw"], row["mw"]),
            (line["fd"], row["fd"]),
            (line["margin"], row["left"]),
            (line["a"], row["temp"][0][-1]),
            (line["b"], row["temp"][1][-1]),
        ]:
            error = max(error, abs(v - ref))
        if name == "M":
            error = max(error, abs(0.95 * line["cell_afd"] - line["cell_fd"] - line["cell_margin"]))
    need(error < 1e-7, "热工读数不对应")
    probe = read(folder / "blender_check.json")
    angle = tip = pixel = 0.0
    if name == "M":
        need([i["frame"] for i in probe] == list(range(1, len(clock) + 1)), "逐帧 Blender 回读")
    for v in probe:
        r = clock[v["frame"] - 1]
        need(
            r["sim_s"] == v["t"] and r["online"] == v["online"] and r["branch"] == v["branch"], "读回绑定"
        )
        angle = max(angle, abs(v["normal_error"]))
        if name == "M":
            tip = max(tip, abs(v["tip_error_m"]))
            p = camera_pixel(r)
            if r["shot"] == 4:
                # This close-up faces the mirror, away from the receiver.
                need(p is None, "镜面特写不应绘制塔顶标注")
                continue
            need(p is not None, "改瞄端点在相机背面")
            pixel = max(pixel, math.dist(p, [1920 * v["camera_x"], 1080 * v["camera_y"]]))
    need(angle < 1.0e-4 and tip < 1.0e-4 and pixel < 0.02, "法向、光路或标注投影偏差")
    result = dict(
        id=film,
        run=run,
        sha=ui["sha"],
        clock=ui["clock"],
        frames=len(clock),
        verified=len(probe),
        thermal_max_error=error,
        max_normal_error=angle,
        notice=NOTE,
    )
    if name == "M":
        audit = read(VALID / "slew" / run / "checked.json")
        for mode, x in audit["optical"]["focus"].items():
            samples = [r for r in clock if r["sim_s"] == x["t"] and r["branch"] == mode]
            need(
                samples
                and all(
                    math.isclose(r["cell_margin"], x["margin"], abs_tol=1.0e-8)
                    and r["cell_id"] == x["cell"]
                    and math.isclose(r["cell_group"], x["twelve_kw_m2"], abs_tol=1.0e-8)
                    for r in samples
                ),
                "同格证据",
            )
        result.update(
            tip_m=tip,
            projection_px=pixel,
            spot_s=x["t"],
            frame=next(i["video_frame"] for i in samples if i["video_s"] == 36),
        )
        dest = VALID / "moviem"
        dest.mkdir(exist_ok=True)
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-threads",
                "1",
                "-ss",
                "36",
                "-i",
                str(folder / "engineering.mp4"),
                "-frames:v",
                "1",
                "-q:v",
                "2",
                "-threads",
                "1",
                "-y",
                str(dest / "engineering-36.jpg"),
            ],
            check=True,
        )
    for variant in ["engineering", "show"]:
        result[variant] = decode(folder / (variant + ".mp4"), status)
    return result


def main():
    limit()
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("films", nargs="*", default=list(SPEC["films"]))
    dest = VALID / "films"
    dest.mkdir(exist_ok=True)
    for key in args.parse_args().films:
        out = check(key)
        write(dest / (key + ".json"), out)
        print(
            key,
            out["verified"],
            out["frames"],
            out["engineering"]["decoded"],
            out.get("projection_px"),
            flush=True,
        )


if __name__ == "__main__":
    main()
