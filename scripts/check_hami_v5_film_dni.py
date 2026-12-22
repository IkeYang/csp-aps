#!/usr/bin/env python3
"""Check finished engineering/show cuts against the archived V5 weather and FD.

Decodes all frames, using at most one cropped video frame in memory. RGB error
measures H.264 reproduction, not physical irradiance error. No runtime files
other than completed assets are necessary.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from cspaps.hami_v3.common import csv_out, sha
from cspaps.hami_v4.shots import frames
from cspaps.hami_v4.spec import clean, read, write
from cspaps.hami_v5 import catalog, film_dni
from cspaps.hami_v5.studio import ASSETS, SAMPLE, sample_settings
from cspaps.hami_v5.terrain import TERRAIN


def checked_status(folder):
    st = read(folder / "status.json")
    assert st["state"] == "complete" and st["id"] == folder.name
    assert st["terrainSha"] == st["settings"]["visual_terrain_sha"] == sha(TERRAIN)
    assert st["run"] == st["settings"]["id"] and st["sha"] == st["settings"]["sha"]
    assert st["files"] and all(name in ASSETS or SAMPLE.fullmatch(name) for name in st["files"])
    for name, expected in st["files"].items():
        assert not (folder / name).is_symlink() and sha(folder / name) == expected, name
    return st


def stream_info(path, cfg):
    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-threads", "1", "-count_frames", "-show_streams",
        "-of", "json", str(path)]))
    (v,) = [s for s in info["streams"] if s["codec_type"] == "video"]
    (a,) = [s for s in info["streams"] if s["codec_type"] == "audio"]
    assert v["width"] == cfg["width"] and v["height"] == cfg["width"] * 9 // 16
    assert int(v["nb_read_frames"]) == cfg["duration"] * cfg["fps"]
    assert Fraction(v["avg_frame_rate"]) == cfg["fps"]
    assert abs(float(v["duration"]) - cfg["duration"]) < .001
    assert abs(float(a["duration"]) - cfg["duration"]) < .1
    # Decode audio as well, stop on any bitstream error.
    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-threads", "1", "-i", str(path),
                    "-map", "0:a", "-f", "null", "-"], check=True)
    return dict(codec=v["codec_name"], audio=a["codec_name"], width=v["width"], height=v["height"],
                frames=int(v["nb_read_frames"]), fps=cfg["fps"], duration=float(v["duration"]))


def compare_video(path, scene, rows, cfg):
    width = cfg["width"]
    scale = width / 1920
    x0, y0, y1 = (round(k * scale) for k in (1522, 201, 430))
    size = round(322 * scale)
    height = y1 - y0 + size
    def crop(image):
        return [image[-size+3:-3, 3:-3], image[3:round(size/4)-3, 3:-3]]
    cmd = ["ffmpeg", "-v", "error", "-xerror", "-threads", "2", "-filter_threads", "1", "-i", str(path),
           "-an", "-vf", f"format=rgb24,crop={size}:{height}:{x0}:{y0}",
           "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    errors = []
    previous = None
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        try:
            for row in rows:
                pixels = proc.stdout.read(size * height * 3)
                assert len(pixels) == size * height * 3
                image = np.frombuffer(pixels, np.uint8).reshape(height, size, 3)
                identity = tuple(row[k] for k in ("branch", "sim_s", "action", "phase", "online"))
                if identity != previous:
                    expected = Image.new("RGB", (width, width * 9 // 16))
                    film_dni.draw_ground(expected, scene, row)
                    reference = crop(np.asarray(expected.crop((x0, y0, x0+size, y0+height)), dtype=np.int16))
                    previous = identity
                errors.append([float(np.mean(np.abs(a-b))) for a, b in zip(crop(image), reference)])
            assert proc.stdout.read(1) == b""
            assert proc.wait() == 0
        finally:
            if proc.poll() is None:
                proc.kill()
    err = np.array(errors)
    result = {key: dict(mean=float(ch.mean()), maxFrameMean=float(ch.max()), worstFrame=int(ch.argmax())+1)
              for key, ch in zip(("ground", "flux"), err.T)}
    # The lossy transfer uses 4:2:0. Thin lines between panels are part of
    # the FD reference, subpixel anti-aliasing cannot be lossless.
    assert (err.max(axis=0) < [15, 24]).all(), result
    return result


def check(folder):
    st = checked_status(folder)
    assert st["mode"] == "film" and st["groundDni"]
    probe = checked_status(folder.parent / st["probe"])
    assert probe["mode"] == "sample" and sample_settings(st["settings"]) == sample_settings(probe["settings"])
    scene = catalog.scene(st["case"])
    assert scene.signature == st["sha"] and scene.data["id"] == st["run"]
    cfg = st["settings"]
    rows = frames(scene, cfg)
    assert st["frames"] == len(rows) == cfg["fps"] * cfg["duration"]
    with TemporaryDirectory(prefix="hami-dni-check-") as temp:
        rebuilt = Path(temp) / "expected.csv"
        csv_out(rebuilt, clean(rows))
        assert sha(rebuilt) == st["files"]["frames.csv"], "camera, action or weather clock mismatch"
    audits = read(folder / "blender_check.json")
    assert audits
    for r in audits:
        match = rows[r["frame"] - 1]
        assert (r["online"], r["t"], r["branch"]) == (match["online"], match["sim_s"], match["branch"])
        assert r["normal_error"] < 1.e-3
    streams = {k: stream_info(folder / (k + ".mp4"), cfg) for k in ("engineering", "show")}
    return dict(job=st["id"], sample=st["probe"], run=st["run"], sha=st["sha"], terrain=st["terrainSha"],
                files=st["files"], streams=streams, clockRows=len(rows), sampleFrames=probe["frames"],
                simulatedSeconds=[rows[0]["sim_s"], rows[-1]["sim_s"]], blenderChecks=len(audits),
                maxNormalError=max(r["normal_error"] for r in audits),
                decodedRgbAbsoluteError=compare_video(folder / "engineering.mp4", scene, rows, cfg))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = check(args.folder)
    write(args.out, result)
    print(json.dumps(result, ensure_ascii=False))
