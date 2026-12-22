"""Graphic layout for the 16:9 review feature. Coordinates use the 1080p master."""

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageEnhance
from cspaps.hami_v4.compose import font
from evidence import NOTE, FPS, TITLES

W, H = 1920, 1080
BG = "#081522"
DARK = "#06101C"
PANEL = "#102537"
LINE = "#294358"
FG = "#F2F9FF"
DIM = "#B6CBD8"
SOFT = "#81A1B5"
MINT = "#5CECD3"
SKY = "#7DC7FF"
SUN = "#FFC476"
WARN = "#FF8977"


def sat(f):
    return min(1.0, max(0.0, f))


def ease(f):
    d = sat(f)
    return d * d * (3 - 2 * d)


def rgb(c):
    return tuple(bytes.fromhex(c.removeprefix("#")))


@lru_cache(maxsize=256)
def face(size, weight):
    if weight in ("num", "small"):
        wt = "Heavy" if weight == "num" else "Bold"
        path = Path(f"/usr/share/fonts/truetype/lato/Lato-{wt}.ttf")
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return font(size, weight in ("bold", "num"), weight == "mono")


@lru_cache(maxsize=3072)
def stamp(txt, size, color, weight):
    ft = face(size, weight)
    left, top, right, bottom = ft.getbbox(txt)
    sh = Image.new("RGBA", (max(1, right - left + 6), max(1, bottom - top + 6)), (0, 0, 0, 0))
    ImageDraw.Draw(sh).text((3 - left, 3 - top), txt, font=ft, fill=color)
    return sh


@lru_cache(maxsize=8)
def veil(w, h, axis, stops):
    extent = w if axis == 0 else h
    alpha = np.interp(np.linspace(0, 1, extent), *zip(*stops)).astype("uint8")
    a = Image.fromarray(alpha.reshape((1, w) if axis == 0 else (h, 1)))
    return a.resize((w, h), Image.Resampling.NEAREST)


def metric(x, d=2):
    return f"{x:+,.{d}f}".replace("-", "−")


class Canvas:
    def __init__(self, img=None):
        self.im = Image.new("RGB", (W, H), BG) if img is None else img
        self.d = ImageDraw.Draw(self.im)

    def rect(self, x, y, w, h, c):
        if w > 0 and h > 0:
            self.d.rectangle((round(x), round(y), round(x + w) - 1, round(y + h) - 1), fill=c)

    def text(self, x, y, s, size=30, c=FG, kind="base", align="l", mx=None, opacity=1):
        obj = stamp(str(s), size, c, kind)
        if mx and obj.width - 6 > mx:
            size = int(size * mx / (obj.width - 6))
            obj = stamp(str(s), size, c, kind)
        if opacity <= 0:
            return x
        dx = x - (obj.width // 2 if align == "c" else obj.width - 3 if align == "r" else 3)
        if dx < -4 or dx + obj.width > W + 4:
            raise ValueError(f"{s} outside layout {dx} to {dx + obj.width}")
        self.im.paste(
            obj,
            (round(dx), round(y - obj.height / 2)),
            obj if opacity >= 1 else obj.getchannel("A").point(lambda k: round(k * opacity)),
        )
        return dx + obj.width - 3

    def line(self, x, y, x1, y1, c=LINE, width=2):
        self.d.line([(round(x), round(y)), (round(x1), round(y1))], fill=c, width=width)

    def dot(self, x, y, r, c):
        self.d.ellipse((x - r, y - r, x + r, y + r), fill=c)

    def darken(self, axis, *stops):
        self.im.paste(rgb(DARK), (0, 0, W, H), veil(W, H, axis, stops))

    def title(self, n, title, t=1):
        p = ease(t * 2.7)
        self.text(88, 162, n, 28, MINT, "bold")
        self.text(88, 243 + 16 * (1 - p), title, 62, FG, "bold", mx=1700, opacity=p)

    def label(self, x, y, col, txt, size=28):
        self.rect(x, y - 8, 16, 16, col)
        self.text(x + 32, y, txt, size, col, "bold")

    def metric(self, x, y, cap, value, unit="", col=FG, size=60):
        self.text(x, y, cap, 27, DIM)
        end = self.text(x, y + 72, value, size, col, "num")
        if unit:
            self.text(end + 16, y + 78, unit, 26, DIM)

    def tex(self, x, y, s, size=30, c=FG):
        return self.text(x, y, s, size, c, "bold")

    def frame(self, i, caption, sim=None):
        if sim is not None and (i < 528 or 1560 <= i < 1800 or i >= 2280):
            self.darken(1, (0, 138), (0.057, 119), (0.138, 0), (0.87, 0), (1, 106))
        self.line(86, 95, 1834, 95, LINE, 2)
        # Brand mark based on the 16 radial sectors and the receiver.
        for n in range(16):
            p = n * math.pi / 8
            self.line(
                111 + 13 * math.cos(p),
                54 + 13 * math.sin(p),
                111 + 23 * math.cos(p),
                54 + 23 * math.sin(p),
                MINT if n < 9 else SUN,
                4,
            )
        self.dot(111, 54, 6, SUN)
        self.text(155, 54, "哈密一期", 29, FG, "bold")
        self.text(295, 54, "APS", 29, MINT, "num")
        self.line(386, 41, 386, 67, SOFT)
        self.text(425, 54, caption, 25, DIM, "bold")
        if sim is not None:
            self.text(1660, 54, "事件时钟", 24, DIM, "base", "r")
            k = f"{sim:03.0f}" if abs(sim - round(sim)) < 1e-8 else f"{sim:.2f}"
            self.text(1834, 54, k + " s", 32, FG, "small", "r")
        else:
            self.text(1834, 54, "内部工程复盘     /     V4.0", 23, DIM, "bold", "r")
        self.text(86, 1026, NOTE, 22, DIM)
        self.text(1834, 1026, "哈密一期     /     2026.06.21     /     合成云影", 22, DIM, "base", "r")
        self.rect(0, 1073, W, 7, LINE)
        self.rect(0, 1073, W * (i + 1) / (100 * FPS), 7, MINT)
        for t, _ in TITLES[1:]:
            self.rect(W * t / 100, 1073, 4, 7, BG)

    def chart(self, box, series, domain, yr, ticks, end=None, limit=None, marker=None, x_ticks=None):
        """Draw true positions, with no shape smoothing or easing of physical values."""
        x, y, w, h = box

        def px(t):
            return x + w * (t - domain[0]) / (domain[1] - domain[0])

        def py(v):
            return y + h * (yr[1] - v) / (yr[1] - yr[0])

        for v in ticks:
            Y = py(v)
            self.line(x, Y, x + w, Y, LINE)
            self.text(x - 18, Y, str(v), 23, DIM, "small", "r")
        if limit is not None:
            Y = py(limit)
            for x0 in range(x, x + w, 22):
                self.line(x0, Y, min(x0 + 11, x + w), Y, WARN, 3)
        if x_ticks:
            for t in x_ticks:
                self.text(px(t), y + h + 36, f"{t} s", 22, DIM, "small", "c")
        for pts, c in series:
            p = [
                (px(a), py(b)) for a, b in pts if domain[0] <= a <= domain[1] and (end is None or a <= end)
            ]
            if p:
                self.d.line(p, fill=c, width=5, joint="curve")
                if end is not None:
                    self.dot(*p[-1], 8, c)
        if marker is not None and domain[0] <= marker <= domain[1]:
            self.line(px(marker), y, px(marker), y + h, DIM, 2)

    def route(self, x, y, t):
        self.text(x, y, "A 路串联", 24, DIM, "bold")
        for j, s in enumerate(("E1", "E2", "E3", "E4", "W5", "W6", "W7", "W8")):
            z = x + 177 + 128 * j
            if j:
                self.line(z - 90, y, z - 37, y, SOFT, 2)
                self.line(z - 44, y - 6, z - 36, y, SOFT, 2)
                self.line(z - 44, y + 6, z - 36, y, SOFT, 2)
            self.text(z, y, s, 31, SUN if j == 0 else MINT if j == 7 else FG, "num", "c")


@lru_cache(maxsize=6)
def photo(path):
    with Image.open(path) as f:
        return ImageEnhance.Color(f.convert("RGB")).enhance(1.13)


def heatmap(array):
    # All E1 columns, 20 axial cells. Each cell represents ~58 by 82 mm.
    area = array[47:67, :48][::-1, :]
    cells = Image.new("RGB", (768, 452), BG)
    g = ImageDraw.Draw(cells)
    vals = [0, 12, 60, 130, 200]
    hues = np.array([rgb(t) for t in ("#FFD18A", "#AD9C72", "#40607B", "#016C75", "#35CBB8")])
    colors = np.stack([np.interp(area, vals, lut) for lut in hues.T], axis=-1)
    colors[area < 0] = rgb("#F45847")
    for j in range(20):
        for k in range(48):
            g.rectangle(
                [k * 16, round(j * 22.6), k * 16 + 14, round((j + 1) * 22.6) - 2],
                fill=tuple(colors[j, k].astype("uint8")),
            )
    g.rectangle((24 * 16 - 3, 223, 25 * 16 + 1, 249), outline=FG, width=4)
    return cells
