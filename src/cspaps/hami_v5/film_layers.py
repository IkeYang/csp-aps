"""Post-tone-map engineering layers for the exact Cycles camera and source frame.

The Blender Object Index pass marks visible receiver pixels only. Ray casting
calculates their ENU cell, so no colour interpolation, screen-to-screen blending,
or material exposure leaks into a measurement. The raw PNG remains untouched.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..hami_v4.compose import SUB, WHITE, Graphic, font
from ..hami_v4.exchange import decoded
from .film_dni import COLOR_BOOK, _matched_sample, draw_ground, rgb
from .photography import axis, basis, project

LABELS = {
    "margin": "复核余量",
    "fd": "入射 FD",
    "afd": "允许 AFD",
    "ratio": "AFD 利用率",
    "material": "管排材质示意",
}


def values_at(scene, row, layer):
    frame = _matched_sample(scene, row)
    grid = scene.data["grid"]
    afd = np.asarray(frame["L"]).reshape(grid)
    fd = np.asarray(frame["fd"]).reshape(grid)
    valid = frame["record"]["valid"]
    if layer == "fd":
        values = fd
    elif not valid:
        values = np.full(grid, np.nan)
    elif layer == "margin":
        values = scene.data["check"] * afd - fd
    elif layer == "ratio":
        values = np.divide(fd, afd, out=np.full_like(fd, np.nan, dtype=float), where=afd > 0)
    elif layer == "afd":
        values = afd
    else:
        raise ValueError("未知受热面叠加")
    review = frame["record"].get("review") or {}
    blocked = None
    if review.get("flags"):
        blocked = decoded(review["flags"], "u1").reshape(grid) & 1
    elif valid and row["branch"] != "recorded":
        from ..hami_v4.spec import normalize

        _, scenario = normalize(scene.data["cfg"])
        if scenario.table:
            nz, na = grid
            blocked = scenario.forbidden(
                (np.arange(na) * 16 // na)[None, :], ((np.arange(nz) + 0.5) / nz)[:, None]
            )
    return values, blocked


def receiver_pixels(row, rec, grid, mask):
    """Integer pixel centres -> cylindrical surface. Origin at upper left."""
    height, width = mask.shape
    y, x = np.nonzero(mask)
    eye = np.asarray(row["eye"], float)
    u, v, d = basis(eye, row["target"])
    lens = 2 * math.tan(math.radians(row["fov"]) / 2) / height
    rays = d[None, :] + (x[:, None] + 0.5 - width / 2) * lens * u + (height / 2 - y[:, None] - 0.5) * lens * v
    a = (rays[:, :2] ** 2).sum(axis=1)
    b = rays[:, :2] @ eye[:2]
    c = eye[0] ** 2 + eye[1] ** 2 - rec["radius"] ** 2
    disc = b * b - a * c
    dist = (-b - np.sqrt(np.maximum(0.0, disc))) / np.maximum(a, 1.0e-14)
    points = eye + rays * dist[:, None]
    az = np.arctan2(points[:, 0], points[:, 1]) / (2 * math.pi) % 1.0
    z = (points[:, 2] - rec["bottom"]) / rec["height"]
    keep = (disc >= 0) & (a > 1.0e-12) & (dist > 0) & (z >= 0.0) & (z < 1.0)
    nz, na = grid
    cell = (z[keep] * nz).astype(int) * na + (az[keep] * na).astype(int) % na
    return y[keep], x[keep], cell


def paint(image, scene, row, folder, layer):
    if layer == "material":
        return 0
    file = Path(folder) / "coverage" / f"screen-{row['frame']:06}.png"
    with Image.open(file) as raw:
        if raw.size != image.size or raw.mode != "L":
            raise ValueError("受热面遮挡蒙版不匹配")
        visible = np.asarray(raw) > 127
    ys, xs, cells = receiver_pixels(row, scene.data["receiver"], scene.data["grid"], visible)
    if not len(cells):
        return 0
    values, blocked = values_at(scene, row, layer)
    color = rgb(layer, values.ravel())[cells]
    if blocked is not None:
        flag = blocked.ravel()[cells].astype(bool)
        color[flag] = COLOR_BOOK["blocked"]
        color[flag & (((xs + ys) % 8) < 2)] = [244, 238, 216]
    pixels = np.array(image)
    pixels[ys, xs, :3] = color
    image.paste(Image.fromarray(pixels))
    return len(cells)


def key(image, layer, check):
    pen = Graphic(image)
    if layer == "material":
        pen.box(685, 44, 505, 68, r=9)
        pen.text(710, 78, "管排示意 · 流向及管数待核", 24, WHITE)
        return
    lo, hi = COLOR_BOOK["scales"][layer]
    span = 414
    n = int(round(span * pen.scale))
    colors = rgb(layer, np.linspace(lo, hi, n))
    pen.box(679, 40, 472, 123, r=11)
    pen.text(704, 68, LABELS[layer], 23, WHITE, True)
    unit = COLOR_BOOK["unit"][layer] or "比值"
    pen.text(1121, 68, unit, 19, SUB, anchor="rm")
    bar = Image.fromarray(np.repeat(colors[None], max(3, round(10 * pen.scale)), 0))
    image.paste(bar, (round(704 * pen.scale), round(91 * pen.scale)))
    ticks = COLOR_BOOK["ticks"][layer]
    for value in ticks:
        x = 704 + span * (value - lo) / (hi - lo)
        label = str(round(value * 100)) if layer == "ratio" else str(value)
        pen.line([(x, 88), (x, 107)], WHITE, 2)
        pen.text(
            x,
            122,
            label + ("+" if value == hi else ""),
            18,
            SUB,
            anchor="rm" if value == hi else "lm" if value == lo else "mm",
        )
    if layer == "ratio":
        x = 704 + span * (check - lo) / (hi - lo)
        pen.line([(x, 84), (x, 109)], "#FFC365", 3)
        pen.text(1121, 146, f"复核 {check:.2%}", 18, "#FFC365", anchor="rm")


def salt_diagram(image, scene, row):
    """Screen-to-screen connections only. No assumed flow inside a panel."""
    pen = Graphic(image)
    rec = scene.data["receiver"]
    order = scene.data["panels"]
    pen.box(54, 297, 558, 133, r=10)
    pen.text(79, 322, "屏间关系  ·  第四屏后换侧  ·  屏内流向待核", 20, WHITE, True)
    for j, b in enumerate(("A", "B")):
        seq = scene.data["paths"][b]
        tone = ("#6CE6D1", "#FFB878")[j]
        y = 364 + 39 * j
        pen.text(79, y, b, 22, tone, True)
        for k, name in enumerate(seq):
            x = 109 + 46 * k
            pen.text(x, y, name, 19, WHITE, True)
            if k < 7:
                pen.text(x + 32, y, "⇄" if k == 3 else "›", 19, tone, True)
        pen.text(591, y, f"{row['ab'[j]]:.2f} ℃", 21, tone, True, anchor="rm")
        z = rec["bottom"] + rec["height"] * (0.705 if j == 0 else 0.285)
        radius = rec["radius"] + 0.18
        angles = [(order.index(name) + 0.5) * 22.5 for name in seq]
        for k, (a, c) in enumerate(zip(angles, angles[1:])):
            # No surveyed crossover pipe. The topology key carries this link.
            if k == 3:
                continue
            delta = (c - a + 180) % 360 - 180
            ts = np.linspace(0, 1, 25)
            points = np.array([axis(a + delta * t, radius, z) for t in ts])
            x, yq, depth, scale = project(row, points, image.width / image.height)
            seen = (
                (points[:, :2] @ np.asarray(row["eye"][:2]) > radius * radius)
                & (depth > 0)
                & (scale * image.height * radius > 60)
            )
            for ii in range(len(ts) - 1):
                if not seen[ii : ii + 2].all() or j and ii % 6 >= 4:
                    continue
                seg = [(1920 * x[m], 1080 * yq[m]) for m in (ii, ii + 1)]
                pen.line(seg, "#082130", 7)
                pen.line(seg, tone, 4)
                if ii == 13:
                    (x1, y1), (x2, y2) = seg
                    sign = 1 if x2 > x1 else -1
                    pen.line([(x2 - sign * 9, y2 - 6), (x2, y2), (x2 - sign * 9, y2 + 6)], tone, 4)


def subject_key(image, scene, row, folder):
    """Label an actual surface or a tracked heliostat without conflating grids."""
    pen = Graphic(image)
    if row["camera"] in ("4", "7"):
        pen.box(54, 447, 558, 87, r=10)
        state = "有光" if row.get("focus_lit") else "无有效反射"
        pen.text(79, 472, f"镜号 {row['focus_id']}   ·   {state}", 23, WHITE, True)
        pen.text(79, 507, f"镜位 DNI  {row['focus_dni']:.1f} W/m²", 21, SUB)
        return
    anchor = row.get("anchor")
    if not anchor or row["camera"] not in ("5", "8"):
        return
    rec = scene.data["receiver"]
    nz, na = scene.data["grid"]
    grid = anchor.get("grid")
    cell = anchor.get("cell")
    name = anchor["panel"]
    # An anchor can be a point in a historical, higher-resolution audit.
    # Report that identity; never index the display grid by an audit cell ID.
    label = f"{name}  ·  {grid}  #{cell}"
    if grid == f"{na}×{nz}" and isinstance(cell, int) and 0 <= cell < na * nz:
        margin, blocked = values_at(scene, row, "margin")
        value = margin.ravel()[cell]
        if blocked is not None and blocked.ravel()[cell]:
            result = "禁照"
        else:
            result = f"余量  {value:+.3f} kW/m²" if math.isfinite(value) else "余量未评估"
        label = "显示格  " + label
    else:
        record = _matched_sample(scene, row)["record"]
        same = record.get("tight") == anchor and record.get("valid")
        q, limit = record.get("spot_q"), record.get("spot_l")
        if same and q is not None and limit is not None:
            result = f"余量  {scene.data['check'] * limit - q:+.3f} kW/m²"
        else:
            result = "精核位置  ·  本帧同点值未封存"
        label = "归档点  " + label
    pen.box(54, 447, 558, 87, r=10)
    pen.text(79, 472, label, 23, WHITE, True)
    pen.text(79, 507, result, 21, SUB)
    point = axis(anchor["az_deg"], rec["radius"], anchor["z_m"])
    if np.dot(point[:2], row["eye"][:2]) <= rec["radius"] ** 2:
        return
    x, y, z, _ = project(row, point)
    if not (z > 0 and 0.01 < x < 0.99 and 0.02 < y < 0.98):
        return
    mask = Path(folder) / "coverage" / f"screen-{row['frame']:06}.png"
    with Image.open(mask) as im:
        if im.getpixel((int(x * im.width), int(y * im.height))) < 128:
            return
    for radius, width, color in [(12, 7, "#0C1A27"), (12, 3, WHITE)]:
        pts = [
            (1920 * x + radius * math.cos(a), 1080 * y + radius * math.sin(a))
            for a in np.linspace(0, math.tau, 41)
        ]
        pen.line(pts, color, width)


def engineering(image, scene, row, cfg, folder, *, hud=True):
    layer = cfg.get("layer", "material")
    count = paint(image, scene, row, folder, layer)
    if cfg.get("saltPaths"):
        salt_diagram(image, scene, row)
    if hud:
        draw_ground(image, scene, row)
    if hud or layer != "material":
        subject_key(image, scene, row, folder)
    if layer != "material" or hud:
        key(image, layer, float(scene.data["check"]))
    if row["camera"] == "4" and not row["focus_lit"]:
        pen = Graphic(image)
        pen.box(680, 206, 514, 62, r=9)
        pen.text(700, 237, "本帧选镜无有效反射 · 停用追光", 23, WHITE, True)
    elif cfg.get("rays") and (cfg["rays"]["incident"] or cfg["rays"]["reflected"]):
        pen = Graphic(image)
        pen.box(1199, 44, 280, 68, r=9)
        if cfg["rays"]["incident"]:
            pen.text(1224, 78, "入射", 22, "#FFC073", True)
        if cfg["rays"]["reflected"]:
            pen.text(1301, 78, "反射中心线", 22, "#65EED8", True)
    return count


def sheet(folder, rows, scene, cfg, timings):
    """Keep 1:1 PNGs for review, plus a bounded contact sheet and per-frame clock."""
    width = cfg["width"]
    columns = min(3, len(rows))
    thumb = 510
    h = round(thumb * 9 / 16)
    band = 65
    height = (len(rows) + columns - 1) // columns
    if height * (h + band) > 30000:
        raise ValueError("样帧过多，请拆分为较短镜段")
    board = Image.new("RGB", (columns * thumb, (h + band) * height), (8, 18, 29))
    painter = ImageDraw.Draw(board)
    records = []
    for i, r in enumerate(rows):
        frame = r["frame"]
        with Image.open(folder / "raw" / f"{frame:06}.png") as file:
            if file.size != (width, width * 9 // 16):
                raise ValueError("原尺寸样帧不匹配")
            image = file.convert("RGB")
        count = engineering(image, scene, r, cfg, folder, hud=False)
        name = f"sample-{frame:06}.png"
        image.save(folder / name, compress_level=2)
        x, y = i % columns * thumb, i // columns * (h + band)
        board.paste(image.resize((thumb - 2, h), Image.Resampling.LANCZOS), (x, y))
        seconds = timings.get(frame)
        text = f"{seconds:.2f} s" if seconds is not None else "未计时"
        painter.text(
            (x + 12, y + h + 5),
            f"机位 {r['camera']}    F{r['probeSourceFrame']}    {r['sim_s']:g} s    {r['branch']}    {text}",
            font=font(19, True),
            fill=WHITE,
        )
        painter.text((x + 12, y + h + 33), r["reason"], font=font(16), fill=SUB)
        records.append(
            dict(
                name=name,
                camera=r["camera"],
                sourceFrame=r["probeSourceFrame"],
                sim=r["sim_s"],
                requested=r["requested_s"],
                shot=r["shot"],
                reason=r["reason"],
                seconds=seconds,
                branch=r["branch"],
                analysisPixels=count,
                width=width,
                height=image.height,
            )
        )
    board.save(folder / "storyboard.jpg", quality=94, subsampling=0)
    return records
