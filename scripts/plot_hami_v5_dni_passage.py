#!/usr/bin/env python3
"""Reproduce the 180 s eastbound cloud illustration from a verified virtual issue."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from cspaps.hami import PANEL_NAMES
from cspaps.hami_v4.compose import font
from cspaps.hami_v5.film_dni import LUT, MAX_DNI, map_image
from cspaps.hami_v5.ground import SHADE, surface
from cspaps.hami_v5.model import DayModel

ROOT = Path(__file__).resolve().parents[1]
NAME = "移动云影-未来180秒-五时刻预测与扇区曲线.png"


def reconstruct(evidence):
    def read(name):
        return json.loads((evidence / f"dni-{name}.json").read_text(encoding="utf-8"))

    weather, verification, actual = (read(name) for name in
                                      ("valid-weather", "valid-time", "passage-observations"))
    assert actual["source"] == "virtual-model" and verification["passed"]
    assert actual["forecastId"] == verification["forecastId"]
    assert verification["session"] == weather["initial"]["session"]
    assert list(PANEL_NAMES) == verification["sectors"]
    checks = {sample["offset"]: sample for sample in verification["measurements"]}
    assert list(checks) == [0, 30, 60, 120, 180] and len(actual["samples"]) == 181
    model = DayModel(weather["initial"]["day"])
    config = weather["receipt"]
    assert config["ok"] and config["weather"]["weather"] == "custom"
    cloud = config["weather"]["cloud"]
    assert cloud["heading"] == 90
    seconds = lambda iso: (datetime.fromisoformat(iso) - model.midnight).total_seconds()
    sky = model.weather(config["weather"], since=seconds(config["startsAt"]))
    issue = seconds(checks[0]["simAt"])
    sectors = model.s.sector
    counts = np.bincount(sectors)
    frames, trace = [], []
    for i, (offset, stamp, observed, active, online) in enumerate(actual["samples"]):
        sec = issue + i
        assert offset == i and stamp == model.civil(sec)
        clear = model.solar(sec)[1]
        tau, cells, phase = sky.sample(sec, issue)
        levels = np.bincount(sectors, weights=clear*tau) / counts
        mean = float(clear * tau.mean())
        assert abs(observed - mean) < 1.e-6
        trace.append((observed, float(levels.min())))
        if i not in checks:
            continue
        row = checks[i]
        assert stamp == row["simAt"] and abs(row["mean"] - mean) < 1.e-6
        assert row["shaded"] == np.count_nonzero(tau < SHADE) and active <= min(online, row["shaded"])
        assert row["lowestSector"] == PANEL_NAMES[levels.argmin()]
        np.testing.assert_allclose(levels, row["sectors"], rtol=0, atol=1.e-6)
        assert max(row["maxAbsoluteErrorWm2"].values()) < 1.e-6
        field = surface(clear, cells, phase)
        frames.append(dict(offset=i, clock=stamp[11:19], mean=mean, low=float(levels.min()),
                           sector=row["lowestSector"], shaded=row["shaded"], active=active,
                           tile=annotate(model.s.model.field, field, sectors, levels.argmin())))
    return frames, np.array(trace), cloud, verification["forecastId"], checks[0]["simAt"][:10]


def annotate(layout, field, sectors, focus):
    """Keep cloud centres and sector membership independent on the map."""
    size = 696
    west, south, east, north = field["bounds"]
    image = map_image(layout, field, size)
    draw = ImageDraw.Draw(image, "RGBA")
    xy = layout.xyz[:, :2]
    points = np.column_stack([(xy[:, 0]-west)/(east-west), (north-xy[:, 1])/(north-south)]) * size
    chosen = sectors == focus
    for (x, y), active in zip(points.round().astype(int).tolist(), chosen):
        draw.rectangle((x-1, y-1, x, y), fill=(255, 255, 255, 225) if active else (5, 25, 50, 151))
    # Label at the outer edge of the highlighted mirror group.
    x, y = points[chosen].mean(axis=0)
    x, y = x+.39*(x-size/2), y+.39*(y-size*.69)
    x, y = np.clip(x, 58, size-58), np.clip(y, 43, size-43)
    draw.rounded_rectangle((x-44, y-28, x+44, y+28), 12, fill="#192b3e", outline="#ffcc89", width=4)
    draw.text((x, y-2), PANEL_NAMES[focus], font=font(32, True), anchor="mm", fill="#ffda9d")
    return image


def draw(frames, trace, cloud, publication, date):
    bg, white, muted, line = "#091925", "#eff8fe", "#b2c7d7", "#284356"
    mint, amber = "#7debdc", "#ffc27d"
    page = Image.new("RGB", (3840, 2160), bg)
    pen = ImageDraw.Draw(page)

    def text(x, y, label, size, colour=white, bold=False, side="l"):
        pen.text((2*x, 2*y), label, font=font(size*2, bold), fill=colour, anchor=side+"m")

    def rule(x, y, w, h, col=line):
        pen.rectangle((2*x, 2*y, 2*(x+w)-1, 2*(y+h)-1), fill=col)

    rule(50, 38, 7, 48, mint)
    text(79, 58, "地面 DNI  ·  未来 180 秒", 39, bold=True)
    text(590, 60, f'云影向东移动   /   速度 {cloud["speed"]:g} m/s   ·   半径 {cloud["radius"]:g} m', 24, muted)
    text(1870, 60, "哈密一期    /    虚拟实时预测", 25, mint, True, "r")
    rule(50, 115, 1820, 2)
    for j, frame in enumerate(frames):
        x = 50 + 368*j
        text(x, 160, f'+{frame["offset"]} 秒' if j else "预测起点", 29, white, True)
        text(x+348, 161, frame["clock"], 23, muted, False, "r")
        mask = Image.new("L", (696, 696))
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, 695, 695), 22, fill=255)
        page.paste(frame["tile"], (2*x, 396), mask)
        text(x, 582, "全场均值", 21, muted)
        text(x+348, 581, f'{frame["mean"]:.1f}', 30, mint, True, "r")
        text(x, 628, "最低扇区  " + frame["sector"], 22, amber, True)
        text(x+348, 627, f'{frame["low"]:.1f}', 30, amber, True, "r")
        text(x, 673, "受遮镜位", 21, muted)
        text(x+348, 673, f'{frame["shaded"]:,} 面', 23, white, False, "r")
    rule(50, 710, 1820, 2)
    text(50, 752, "逐秒变化", 25, white, True)
    for x, label, colour in [(240, "全场镜位均值", mint), (488, "每秒最低的扇区均值", amber)]:
        rule(x, 751, 32, 4, colour)
        text(x+46, 752, label, 21, colour)
    text(1870, 752, "白色镜位属于当时均值最低的扇区    ·    辐照度单位 W/m²", 20, muted, side="r")
    v = lambda val: 953-146*val/800
    u = lambda t: 122+1714*t/180
    for val in (0, 400, 800):
        text(94, v(val), str(val), 18, muted, side="r")
        rule(122, v(val), 1715, 1)
    for j in range(0, 181, 30):
        text(u(j), 976, f"+{j} s" if j else "0 s", 18, muted, side="m")
        rule(u(j), 802, 1, 152)
    for index, ink in enumerate([mint, amber]):
        pen.line([(2*u(i), 2*v(value)) for i, value in enumerate(trace[:, index])], fill=ink, width=8)
        for frame in frames:
            t = frame["offset"]
            x, y = 2*u(t), 2*v(trace[t, index])
            pen.ellipse((x-13, y-13, x+13, y+13), fill=ink, outline=bg, width=4)
    text(50, 1031, "北向朝上   ·   14,500 个镜位含未投入   ·   透过率低于 95% 计受遮", 18, muted)
    text(1870, 1031, date+" 北京时间   /   "+publication, 17, muted, side="r")
    ramp = LUT[np.rint(np.linspace(0, MAX_DNI, 780)).astype(int)]
    page.paste(Image.fromarray(np.repeat(ramp[None], 18, axis=0)), (1550, 2058))
    text(761, 1031, "0", 18, muted, side="r")
    text(1178, 1031, "1,200+ W/m²", 17, muted)
    return page.resize((1920, 1080), Image.Resampling.LANCZOS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    packaged = (ROOT / "delivery-manifest.json").exists()
    parser.add_argument("--evidence", type=Path, default=ROOT/("evidence" if packaged else "results/hami_v5/acceptance"))
    parser.add_argument("--png", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    data = reconstruct(args.evidence)
    draw(*data).save(args.png)
    result = dict(passed=True, file=NAME, forecastId=data[3], plottedSeconds=len(data[1]), sha256=sha256(args.png.read_bytes()).hexdigest(),
                  frames=[{k: v for k, v in f.items() if k != "tile"} for f in data[0]],
                  note="Reconstructed deterministic virtual sky, checked at five forecast offsets and against 181 subsequent field means.")
    if args.report:
        args.report.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
