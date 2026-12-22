#!/usr/bin/env python3
"""Verify the six reference 1080p DNI downloads against weather and mirror records.

Run in a checkout or an unpacked V5 delivery. Does not write into the inputs.
"""
import argparse
import csv
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from check_hami_v5_dni import sky

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = (
    "慢泵云散-104至112秒-地面DNI对照.png", "慢泵云散-104至112秒-E2增减图.png",
    "慢泵云散-104秒-E2地面DNI.png", "移动云影-虚拟实时-地面DNI.png",
    "移动云影-当前与预测120秒-地面DNI.png", "移动云影-换单后预测30秒-增减图.png",
)
TABLE = "慢泵云散-104至112秒-逐镜DNI对照.csv"


def verify_pixels(rgb, expected, difference):
    """Test both sides of the physical edge, tolerating mirror and label overlays."""
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    if difference:
        masks = [
            ("increase", expected > 320, red - blue > 45),
            ("decrease", expected < -320, blue - red > 45),
            ("unchanged", abs(expected) < .5, abs(red - blue) < 38),
        ]
    else:
        masks = [
            ("shadow", expected < 180, blue - red > 36),
            ("clear", expected > 790, red - blue > 40),
        ]
    checks = {}
    for label, region, classified in masks:
        if region.any():
            rate = float(np.mean(classified[region]))
            assert rate > .75, (label, rate)
            checks[label] = rate
    assert checks
    return checks


def verify_bars(image, diff):
    """Compare every signed bar against the ENU mirror-weighted sector means."""
    span = max(.1, np.max(abs(diff)))
    widths = []
    for i, d in enumerate(diff):
        y = round(367 + i * 37.1)
        row = image[y, 1519:1745].astype(int)
        color = (255, 191, 118) if d > 0 else (125, 206, 255)
        hit = np.flatnonzero(np.max(abs(row - color), axis=1) < 8)
        length = 113 * abs(d) / span if abs(d) >= .05 else 0
        assert abs(len(hit) - length) < 2.5, (i, d, length, len(hit))
        if len(hit) > 2:
            assert np.sign(hit.mean() - 112.5) == np.sign(d)
        widths.append(int(len(hit)))
    return widths


def check(source, evidence):
    def read(name):
        return json.loads((evidence / (name + ".json")).read_text(encoding="utf-8"))

    with (source / TABLE).open(encoding="utf-8-sig", newline="") as fp:
        mirrors = list(csv.DictReader(fp))
    assert len(mirrors) == len({row["kks"] for row in mirrors}) == 14500
    sectors = read("dni-valid-time")["sectors"]
    group = np.array([sectors.index(m["sector"]) for m in mirrors])
    assert len(sectors) == 16 and (np.bincount(group) > 0).all()

    def col(k):
        return np.array([float(m[k]) for m in mirrors])

    # Pixel centres for the two 670 px square maps, row 0 facing north.
    p = (np.arange(670) + .5) * 2000 / 670
    x, y = np.meshgrid(p - 1000, 1380 - p)
    east, north = col("east_m"), col("north_m")

    def weather(cells, phase, mean):
        tr = sky(east, north, cells, phase)
        clear = mean / tr.mean()
        assert 799 < clear < 801
        values = clear * tr
        means = np.bincount(group, weights=values) / np.bincount(group)
        return clear * sky(x, y, cells, phase), means, values

    b = weather([[[548, 720, 410, .9]], []], 0, col("reference_dni_W_m2").mean())
    sunny = weather([[], []], 0, col("dni_W_m2").mean())
    assert np.max(abs(b[2] - col("reference_dni_W_m2"))) < .001
    assert np.max(abs(sunny[2] - col("dni_W_m2"))) < .001
    b_shaded = b[2] < 760
    sector_counts = np.bincount(group[b_shaded], minlength=16)
    active_counts = np.bincount(group[b_shaded & (col("reference_active") > 0)], minlength=16)
    assert sector_counts.tolist() == [268, 889, 509] + [0]*13
    assert active_counts.tolist() == [249, 889, 509] + [0]*13

    def moving(config, observations, seq):
        condition = read(config)["receipt"]
        row = next(item for item in read(observations)["samples"] if item["seq"] == seq)
        sec = (datetime.fromisoformat(row["time"]) - datetime.fromisoformat(condition["startsAt"])).total_seconds()
        cloud = condition["weather"]["cloud"]
        assert 12 <= sec <= 300 and cloud["heading"] == 90
        knot = sec // 8
        shapes = [[[cloud["x"] + 8*i*cloud["speed"], cloud["y"], cloud["radius"], cloud["depth"]]]
                  for i in [knot, knot+1]]
        return weather(shapes, sec/8-knot, row["metrics"]["dni"])

    first, left, right = [moving("dni-valid-weather", "dni-export-times", seq) for seq in (89, 198, 306)]
    before, after = [moving("dni-transition-weather", "dni-transition", seq) for seq in (632, 651)]
    samples = [(b, sunny, False), (b, sunny, True), (b, None, False),
               (first, None, False), (left, right, False), (before, after, True)]
    output = {}
    for name, (a, z, delta) in zip(SAMPLES, samples, strict=True):
        path = source/name
        with Image.open(path) as im:
            assert im.format == "PNG" and im.size == (1920, 1080)
            pixels = np.array(im.convert("RGB"))
        row = dict(sha256=sha256(path.read_bytes()).hexdigest(),
                   left=verify_pixels(pixels[185:855, 48:718], a[0], False))
        if z:
            expected = z[0] - a[0] if delta else z[0]
            row["right"] = verify_pixels(pixels[185:855, 744:1414], expected, delta)
            row["barWidths"] = verify_bars(pixels, z[1] - a[1])
            row["changeWm2"] = (z[1] - a[1]).tolist()
        output[name] = row
    return dict(passed=True, files=output, sectors=sectors, bShaded=sector_counts.tolist(),
                bShadedActive=active_counts.tolist(), tableSha256=sha256((source/TABLE).read_bytes()).hexdigest(),
                note="Colour agreement tests allow for mirror marks and labels. They do not measure forecast skill.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    packaged = (ROOT / "delivery-manifest.json").exists()
    parser.add_argument("--source", type=Path, default=ROOT/("examples" if packaged else "results/hami_v5/delivery"))
    parser.add_argument("--evidence", type=Path, default=ROOT/("evidence" if packaged else "results/hami_v5/acceptance"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = json.dumps(check(args.source, args.evidence), indent=2, allow_nan=False, ensure_ascii=False)
    if args.out:
        args.out.write_text(result+"\n", encoding="utf-8")
    else:
        print(result)
