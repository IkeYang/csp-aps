"""V5 engineering cut. Match the archived optical frame, including weather phase."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..hami_v4.compose import AMBER, Graphic, RED, SUB, TEAL, WHITE, font, number
from ..hami_v4.exchange import decoded
from .ground import distribution


COLOR_BOOK = json.loads((Path(__file__).resolve().parents[1]/"data/twin5/scales.json").read_text(encoding="utf8"))
STOPS = COLOR_BOOK["ramps"]["dni"]
MAX_DNI = COLOR_BOOK["scales"]["dni"][1]
FD_STOPS = COLOR_BOOK["ramps"]["fd"]
MAX_FD = COLOR_BOOK["scales"]["fd"][1]


def rgb(layer, values):
    points=np.asarray(COLOR_BOOK["ramps"][layer])
    lo,hi=COLOR_BOOK["scales"][layer]
    data=np.asarray(values,float)
    unit=(data-lo)/(hi-lo)
    channels=np.stack([np.interp(unit,points[:,0],v) for v in points[:,1:].T],axis=-1)
    return np.where(np.isfinite(data)[...,None],np.floor(channels+.5),COLOR_BOOK["missing"]).astype(np.uint8)


BRANCH_LABEL = dict(aps="动态 APS", hold="保持原镜单", fixed="固定动作", conservative="模拟保守", recorded="虚拟采样")
_points = np.asarray(STOPS)
LUT = np.column_stack([np.interp(np.arange(MAX_DNI + 1) / MAX_DNI, _points[:, 0], channel)
                       for channel in _points[:, 1:].T])
LUT = np.floor(LUT + .5).astype(np.uint8)
FD_LUT = np.column_stack([np.interp(np.arange(MAX_FD + 1) / MAX_FD, np.asarray(FD_STOPS)[:, 0], channel)
                          for channel in np.asarray(FD_STOPS)[:, 1:].T])
FD_LUT = np.floor(FD_LUT + .5).astype(np.uint8)


def _matched_sample(scene, row):
    data = scene.data
    if row["run_id"] != data["id"] or row["sha"] != scene.signature:
        raise ValueError("地面 DNI 与成片来源不一致")
    f = scene.frame(row["branch"], row["sim_s"])
    record = f["record"]
    if (row["sim_s"] != record["t"] or row["action"] != record["action"] or
            row["phase"] != record["phase"] or row["online"] != f["mask"].sum()):
        raise ValueError("地面 DNI 与成片的帧时钟或动作不一致")
    return f


def _ground(scene, row, f):
    data, record = scene.data, f["record"]
    if row["branch"] == "recorded":
        if row["sample_id"] != record["scene"]:
            raise ValueError("虚拟片段采样编号不一致")
        clouds, phase = data["weatherStates"][record["action"]]
        clear = scene.dni_for(record["action"])
    else:
        j, _ = scene._field_index(record)
        a, b = scene.knots[j:j+2]
        phase = float(np.clip((record["phase"]-a)/(b-a), 0., 1.))
        clouds = data["clouds"][j:j+2]
        clear = data["cfg"]["dni"]
    return distribution(clear, f["tau"], clouds, phase, scene.sector, f["mask"])


def weather_frame(scene, row):
    return _ground(scene, row, _matched_sample(scene, row))


def map_image(scene, g, width):
    n = g["size"]
    field = (decoded(g["raster"], "<u2").reshape(n, n) * g["scale"] if "raster" in g
             else np.full((n, n), g["constant"]))
    image = Image.fromarray(LUT[np.floor(np.clip(field, 0, MAX_DNI) + .5).astype(int)])
    image = image.resize((width, width), Image.Resampling.BILINEAR, box=(.5, .5, n-.5, n-.5))
    west, south, east, north = g["bounds"]
    x = np.clip(np.rint((scene.xyz[:, 0] - west) * width / (east - west)), 0, width - 1).astype(int)
    y = np.clip(np.rint((north - scene.xyz[:, 1]) * width / (north - south)), 0, width - 1).astype(int)
    rgb = np.array(image)
    rgb[y, x] = rgb[y, x] * .65 + [4, 10, 18]
    image = Image.fromarray(rgb)
    d = ImageDraw.Draw(image)
    x0, y0, r = -west * width / (east-west), north * width / (north-south), max(3, width * .018)
    d.ellipse((x0-r, y0-r, x0+r, y0+r), fill="#092138", outline=WHITE, width=max(1, round(r * .27)))
    d.ellipse((x0-r*.3, y0-r*.3, x0+r*.3, y0+r*.3), fill=WHITE)
    return image


def flux_image(values, grid, width):
    """Unfold the display grid from E1 to W1 with the top tube row at the top."""
    fd = np.asarray(values).reshape(grid)
    if not np.isfinite(fd).all() or (fd < 0).any():
        raise ValueError("影片热流记录无效")
    colors = rgb("fd",fd[::-1])
    return Image.fromarray(colors).resize((width, round(width / 4)), Image.Resampling.NEAREST)


def _headline(data, row):
    """Report the request and effect separately. Label whole-event analysis explicitly."""
    branches = data["branches"]
    key, t = row["branch"], row["sim_s"]
    label, prefix = BRANCH_LABEL[key], data["scenario"]["code"] + "  ·  "
    if key == "recorded":
        return label + "  /  逐秒封存", prefix + "对应同一采样的姿态、辐照与热流"
    b, baseline = branches[key], branches.get("conservative")
    issued = [v for v in b["commands"] if v["request"] <= t]
    if issued:
        req = issued[-1]
        actions = "  ".join(f"{title} {int(req[k])} 面" for k, title in
                            (("removed", "撤出"), ("added", "回投"), ("aimed", "改瞄")) if req.get(k))
        if t < req["effective"]:
            return label + "  /  " + (actions or "调镜"), prefix + (
                f'{req["request"]:g} s 请求，预计 {req["effective"]:g} s 生效')
        if key == "aps" and baseline and req.get("added") and req is b["commands"][-1] and t >= req["effective"] + 10:
            a, c = b["summary"], baseline["summary"]
            if a["passed"] and c["passed"]:
                diff, energy = a["min_online"] - c["min_online"], a["energy"] - c["energy"]
                return (f'较模拟保守  /  {energy:+.4f} MWh(th)',
                        f'{data["end"] - data["start"]:g} s 复盘  ·  两方案均通过，最低在投差 {diff:+,} 面')
        return label + "  /  " + (actions or "调镜"), prefix + (
            f'{req["request"]:g} s 请求，{req["effective"]:g} s 已模拟生效')
    latest = next((d for d in reversed(b["decisions"]) if d["published"] <= t), None)
    if latest and (latest.get("hold") or {}).get("first") is not None:
        h = latest["hold"]
        return label + "  /  预判风险", prefix + (
            f'保持镜位预计于 {h["first"]:.2f} s 触及 {h.get("first_constraint") or "复核线"}')
    return label + "  /  镜场与吸热器", prefix + "地面辐照与管屏入射热流同步回放"


def _history(pen, data, row):
    """Compare the minimum across all audit grids. This is not one fixed receiver cell."""
    policy, now = row["branch"], row["sim_s"]
    start, end = data["start"], data["end"]
    branches = data["branches"]
    codes = [policy]
    if policy == "aps" and "hold" in branches:
        codes.append("hold")
    records = [branches[k]["frames"] for k in codes]
    def valid(rec):
        return rec["valid"] and rec.get("left") is not None and np.isfinite(rec["left"])
    values = [r["left"] for rows in records for r in rows if valid(r)]
    if len(values) < 2 or end <= start:
        return
    lo, hi = min(0., min(values)), max(0., max(values))
    step = max(1., (hi - lo) * .1)
    lo, hi = lo - step, hi + step
    x = lambda t: 89 + 487 * (t-start) / (end-start)
    y = lambda v: 707 - 87 * (v-lo) / (hi-lo)
    pen.box(54, 554, 558, 226)
    pen.text(82, 589, "全程复盘   /   最小复核余量", 24, WHITE, True)
    pen.text(582, 589, "kW/m²", 22, SUB, anchor="rm")
    pen.line([(87, y(0)), (578, y(0))], RED, 1)
    pen.text(74, y(0), "0", 16, RED, anchor="mm")
    for j in reversed(range(len(records))):
        pts, tone = [], (TEAL, AMBER)[j]
        for r in records[j]:
            if valid(r):
                pts.append((x(r["t"]), y(r["left"])))
            else:
                if len(pts) > 1:
                    pen.line(pts, tone, 3)
                pts = []
        if len(pts) > 1:
            pen.line(pts, tone, 3)
        xx = 87 + 173*j
        pen.line([(xx, 742), (xx+25, 742)], tone, 4)
        pen.text(xx+34, 742, BRANCH_LABEL[codes[j]], 21, tone)
    pen.line([(x(now), 614), (x(now), 713)], WHITE, 2)
    pen.text(582, 742, f'{start:g}–{end:g} s', 20, SUB, anchor="rm")


def draw_ground(image, scene, row):
    sample = _matched_sample(scene, row)
    field = _ground(scene, row, sample)
    pen = Graphic(image)
    scale = pen.scale
    width = round(322 * scale)
    title, detail = _headline(scene.data, row)
    title_width = font(round(33*scale), True).getlength(title)/scale + 123
    detail_width = font(round(23*scale)).getlength(detail)/scale + 58
    pen.title("V5", title, detail, max(680, title_width, detail_width))
    _history(pen, scene.data, row)
    pen.box(1500, 138, 366, 196, r=15)
    pen.text(1522, 171, "16 屏 FD", 24, WHITE, True)
    pen.text(1844, 171, f"0–{MAX_FD:,}+ kW/m²", 20, SUB, anchor="rm")
    flux = flux_image(sample["fd"], scene.data["grid"], width)
    image.paste(flux, (round(1522*scale), round(201*scale)))
    for i in range(1, 16):
        x = 1522 + 322 * i / 16
        pen.line([(x, 201), (x, 281)], (7, 20, 34, 114), 1)
    for i in (0, 3, 7, 8, 12, 15):
        x = 1522 + 322 * (i+.5) / 16
        pen.text(x-7 if i == 7 else x+7 if i == 8 else x, 305, scene.data["panels"][i], 18, SUB, anchor="mm")
    pen.box(1500, 355, 366, 608, r=15)
    pen.text(1522, 394, "地面 DNI", 26, WHITE, True)
    pen.text(1844, 394, "北向朝上", 20, SUB, anchor="rm")
    raster = map_image(scene, field, width)
    image.paste(raster, (round(1522*scale), round(430*scale)))
    bar = Image.fromarray(LUT[None]).resize((width, max(4, round(scale * 8))))
    image.paste(bar, (round(1522*scale), round(769*scale)))
    pen.text(1522, 799, "0", 18, SUB, mono=True)
    pen.text(1844, 799, f"{MAX_DNI:,}+ W/m²", 18, SUB, anchor="rm")
    pen.line([(1522, 825), (1844, 825)], "#475761", 1)
    pen.text(1522, 863, "镜位均值", 22, SUB)
    pen.text(1844, 863, number(field["mean"], 1) + " W/m²", 26, TEAL, True, anchor="rm")
    pen.text(1522, 917, "云下在投", 22, SUB)
    pen.text(1844, 917, number(field["shadedActive"], 0) + " 面", 26, WHITE, True, anchor="rm")
