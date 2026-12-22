"""Local engineering and clean presentation cuts, generated from the same raw Blender frames."""

from __future__ import annotations

import json
import math
import os
import subprocess
import wave
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont

from .resources import ensure_capacity, limit
from .spec import NOTE, write

WHITE = "#f5faff"
SUB = "#bad0e0"
TEAL = "#62eed6"
AMBER = "#ffc16c"
RED = "#ff8275"
NAVY = (7, 20, 34, 218)
LINE = (142, 188, 216, 83)


def soundtrack(dest, seconds):
    """Original, deterministic modal score. Smooth bass, suspended chords and FM glass pulses."""
    rate = 48000
    n = rate * seconds
    audio = np.zeros((n, 2), np.float64)
    rng = np.random.default_rng(20261218)

    def tone(start, length, note, amp, kind=0, panning=0.0):
        i = int(start * rate)
        m = min(int(length * rate), n - i)
        if m <= 0:
            return
        t = np.arange(m) / rate
        hz = 440 * 2 ** ((note - 69) / 12)
        w = 2 * np.pi * hz * t
        if kind == 0:
            s = (
                np.sin(w + 0.22 * np.sin(t * 1.12))
                + 0.49 * np.sin(w * 1.0019 + 0.61)
                + 0.14 * np.sin(2 * w + 0.2)
            )
            s *= np.minimum(1, t / 0.83) * np.clip((length - t) / 2, 0, 1)
        elif kind == 1:
            s = (
                np.sin(w + 0.73 * np.sin(2.003 * w) * np.exp(-2 * t))
                + 0.24 * np.sin(2 * w)
                + 0.085 * np.sin(4 * w)
            )
            s *= np.minimum(1, t / 0.014) * np.exp(-2.6 * t) * np.minimum(1, (length - t) / 0.16)
        elif kind == 2:
            s = np.sin(w + 3 * (1 - np.exp(-21 * t))) * np.exp(-7.3 * t) * np.minimum(t / 0.009, 1)
        else:
            s = rng.standard_normal(m)
            s = np.diff(s, prepend=0) * np.exp(-26 * t) * np.minimum(t / 0.009, 1)
        audio[i : i + m] += amp * s[:, None] * np.sqrt([(1 - panning) * 0.5, (1 + panning) * 0.5])

    harmony = [
        [38, 45, 52, 57, 62, 64],
        [34, 41, 48, 53, 57, 62],
        [41, 48, 55, 60, 64, 69],
        [36, 43, 50, 55, 60, 64],
        [38, 45, 52, 57, 62, 65],
        [34, 41, 48, 53, 57, 60],
        [31, 38, 45, 50, 53, 57],
        [36, 43, 50, 55, 62, 64],
    ]
    beat = 0.625
    for b in range(math.ceil(seconds / 5)):
        notes = harmony[b % len(harmony)]
        for j, p in enumerate(notes):
            tone(b * 5 + j * 0.078, 7.6, p, 0.068 if j < 2 else 0.033, 0, 0.5 * math.sin(1.7 * j + b))
        for j in range(16):
            t = b * 5 + j * beat / 2
            if (j % 2 == 0 or 20 < t < 49) and j not in (7, 13):
                k = [2, 4, 3, 5, 4, 3, 4, 2][j % 8]
                tone(
                    t,
                    2.4,
                    notes[k] + (12 if j % 4 else 0),
                    0.049 if j % 4 == 0 else 0.024,
                    1,
                    0.6 * math.cos(j * 2.9),
                )
            if j % 4 == 0 and 5 < t < seconds - 2:
                tone(t, 0.66, notes[0] if j % 8 == 0 else 34, 0.123, 2)
            if j % 4 == 2 and 10 < t < seconds - 4:
                tone(t, 0.33, 82, 0.007, 3, 0.44)
    for lag, gain in ((0.3125, 0.19), (0.625, 0.125), (1.2, 0.06)):
        s = int(rate * lag)
        audio[s:] += audio[:-s, ::-1] * gain
    t = np.arange(n) / rate
    audio *= np.minimum(1, np.minimum(t / 1.1, (seconds - t) / min(seconds * 0.28, 3.8)))[:, None]
    audio = np.tanh(1.4 * audio)
    audio *= 0.69 / max(0.01, np.abs(audio).max())
    with wave.open(str(dest), "wb") as w:
        w.setparams((2, 2, rate, n, "NONE", "not compressed"))
        w.writeframes((audio * 32765).astype("<i2").tobytes())


@lru_cache(maxsize=130)
def font(size, bold=False, mono=False):
    if mono:
        path = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono" + ("-Bold" if bold else "") + ".ttf"
        return ImageFont.truetype(path, size)
    path = os.environ.get(
        "HAMI_CJK_BOLD" if bold else "HAMI_CJK_FONT",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-" + ("Bold" if bold else "Regular") + ".ttc",
    )
    return ImageFont.truetype(path, size, index=2 if path.endswith(".ttc") else 0)


def number(n, d=2, plus=False):
    if n is None or not np.isfinite(n):
        return "—"
    return format(n, ("+" if plus else "") + ",." + str(d) + "f")


class Graphic:
    def __init__(self, img):
        self.img = img
        self.scale = img.width / 1920
        self.d = ImageDraw.Draw(img, "RGBA")

    def box(self, x, y, w, h, fill=NAVY, r=12, outline=LINE):
        u = self.scale
        self.d.rounded_rectangle(
            (x * u, y * u, (x + w) * u, (y + h) * u),
            r * u,
            fill=fill,
            outline=outline,
            width=max(1, round(u)),
        )

    def text(self, x, y, body, size=30, color=WHITE, bold=False, mono=False, anchor="lm", shade=False):
        u = self.scale
        f = font(max(8, round(size * u)), bold, mono)
        if shade:
            self.d.text(
                (x * u + 1, y * u + 1),
                str(body),
                font=f,
                fill=(4, 13, 22, 166),
                anchor=anchor,
                stroke_width=1,
                stroke_fill=(5, 15, 28, 66),
            )
        self.d.text((x * u, y * u), str(body), font=f, fill=color, anchor=anchor)

    def line(self, pts, col, width=2):
        u = self.scale
        self.d.line(
            [(a * u, b * u) for a, b in pts], fill=col, width=max(1, round(width * u)), joint="curve"
        )

    def progress(self, pos):
        self.line([(54, 1048), (1866, 1048)], (209, 231, 252, 116), 3)
        self.line([(54, 1048), (54 + 1812 * pos, 1048)], TEAL, 4)

    def title(self, n, title, details, w=730):
        self.box(54, 148, w, 126)
        self.box(54, 163, 5, 95, TEAL, r=1, outline=None)
        self.text(83, 189, n, 22, TEAL, True, True)
        self.text(147, 189, title, 33, WHITE, True)
        self.text(82, 240, details, 23, SUB)

    def pair(self, x, y, desc, value, unit="", color=WHITE):
        self.text(x, y, desc, 22, SUB)
        self.text(x, y + 47, value, 36, color, True, True)
        if unit:
            self.text(x + len(value) * 22 + 12, y + 50, unit, 20, SUB)

    def explanation(self, title, body):
        self.box(54, 833, 1812, 150)
        self.text(89, 880, title, 35, WHITE, True)
        self.text(89, 941, body, 27, SUB)

    def chart(self, trace, check, now):
        if not trace:
            return
        q = np.array(trace["fd"], float)
        L = np.array(trace["afd"], float) * check
        t = np.array(trace["t"])
        if not np.isfinite(L).all():
            return
        left = 1245
        top = 228
        self.box(left, top, 620, 420)
        self.text(left + 30, top + 44, "同格预测", 27, WHITE, True)
        self.text(left + 588, top + 44, "入射 kW/m²", 21, SUB, anchor="rm")
        self.text(
            left + 30,
            top + 88,
            trace["spot"]["panel"]
            + "   /   "
            + number(trace["spot"]["z_m"], 3)
            + " m   /   "
            + number(trace["spot"]["az_deg"], 3)
            + "°",
            23,
            SUB,
        )
        lo = float(min(q.min(), L.min())) - 12.0
        hi = float(max(q.max(), L.max())) + 12.0
        start = t[0]
        end = min(start + 110, t[-1])
        x = lambda a: left + 92 + 486 * (a - start) / max(1.0, end - start)
        y = lambda b: top + 310 - 166 * (b - lo) / (hi - lo)
        for v in np.linspace(lo, hi, 4):
            self.line([(x(start), y(v)), (x(end), y(v))], LINE, 1)
            self.text(left + 72, y(v), number(v, 0), 17, SUB, mono=True, anchor="rm")
        for a in np.linspace(start, end, 5):
            self.text(x(a), top + 334, number(a, 0) + "s", 17, SUB, mono=True, anchor="mm")
        for vec, col in ((L, AMBER), (q, TEAL)):
            self.line([(x(a), y(b)) for a, b in zip(t, vec) if a <= end], col, 3)
        if start <= now <= end:
            self.line([(x(now), top + 139), (x(now), top + 310)], (239, 247, 255, 170), 2)
            self.text(x(now), top + 121, "当前", 17, WHITE, anchor="mm")
        v = np.flatnonzero((q > L) & (t <= end))
        if len(v):
            i = v[0]
            self.line([(x(t[i]), top + 119), (x(t[i]), top + 310)], RED, 2)
            self.text(x(t[i]) + 10, top + 118, "越线", 20, RED, True)
        self.line([(left + 44, top + 378), (left + 88, top + 378)], TEAL, 4)
        self.text(left + 102, top + 378, "预测 FD", 22, TEAL)
        self.line([(left + 280, top + 378), (left + 324, top + 378)], AMBER, 4)
        self.text(left + 338, top + 378, "0.95 × 预测 AFD", 22, AMBER)


def camera_pixel(row):
    """Uncropped output coordinates, checked against Blender's world_to_camera_view."""
    eye = np.asarray(row["eye"],dtype=float)
    forward = np.asarray(row["target"]) - eye
    distance = np.linalg.norm(forward)
    if not np.isfinite(distance) or distance < 1.e-10:
        return None
    forward /= distance
    right = np.cross(forward, (0, 0, 1))
    horizontal = np.linalg.norm(right)
    if horizontal < 1.e-10:
        return None
    right /= horizontal
    up = np.cross(right, forward)
    delta = np.asarray(row["center_xyz"]) - eye
    depth = np.dot(delta, forward)
    if depth <= 0:
        return None
    unit = 540.0 / (depth * math.tan(math.radians(row["fov"] / 2)))
    return 960 + unit * np.dot(delta, right), 540 - unit * np.dot(delta, up)


def aim_label(g, row, color, shift=0):
    """Identify the actual centre ray of one mirror. No arbitrary screen-space offset."""
    xy = camera_pixel(row)
    if xy is None:
        return
    x, y = xy
    if not (540 < x < 1170 and 240 < y < 766):
        return
    x += shift
    u = g.scale
    for r, col in [(19, NAVY), (15, color), (11, NAVY), (5, color)]:
        g.d.ellipse(((x - r) * u, (y - r) * u, (x + r) * u, (y + r) * u), fill=col)
    g.line([(x + 14, y), (x + 50, y), (x + 76, y - 26), (x + 97, y - 26)], NAVY, 6)
    g.line([(x + 14, y), (x + 50, y), (x + 76, y - 26), (x + 97, y - 26)], color, 2)
    g.box(x + 97, y - 51, 175, 50, r=7)
    g.text(x + 185, y - 27, number(row["center_z"], 3) + " m", 23, color, True, True, "mm")


def movement_story(g, s, cfg, phase, row, compare):
    """Engineering cut for the two E1 trajectories. The public cut has no overlays."""
    m = s["motion"]
    count = len(m["indices"])
    b = s["branches"]["aps"]
    first, back = b["commands"]
    if phase < 35:
        g.title(
            "03",
            f"{count} 面镜保持在投，改变瞄准高度",
            f"{first['request']:g} s 请求    /    {first['start']:g} s 起转    /    {first['effective']:g} s 到位",
            780,
        )
        if phase >= 28:
            aim_label(g, row, TEAL)
        g.box(54, 803, 1002, 166)
        g.pair(88, 850, "中心命中高度", number(row["center_z"], 3), "m", TEAL)
        g.pair(365, 850, "全场最小余量", number(row["margin"], 3, True), "kW/m²")
        g.pair(708, 850, "镜面最大转角", number(m["angle_max_deg"], 4), "°")
        g.box(1264, 854, 602, 115)
        g.text(1296, 889, "追踪镜号    " + s["kks"][row["focus"]], 25, WHITE, True)
        g.text(1296, 936, "按镜面法向的最短弧模拟，未经驱动器标定", 22, SUB)
    elif phase < 50:
        g.line([(960, 0), (960, 1080)], (247, 248, 255, 204), 2)
        g.box(708, 49, 504, 60, r=8)
        g.text(
            960,
            79,
            f"04    回瞄    {back['start']:g} s 至 {back['effective']:g} s",
            25,
            WHITE,
            True,
            anchor="mm",
        )
        for x, label, v, col in ((0, "到位切换", compare, AMBER), (960, "平滑改瞄", row, TEAL)):
            g.box(x + 54, 148, 380, 75)
            g.text(x + 85, 185, label, 30, col, True)
            g.text(x + 250, 187, s["kks"][row["focus"]], 18, SUB, True, True)
            aim_label(g, v, col, x - 480)
            g.box(x + 54, 776, 852, 181)
            p = v.get("cell_panel")
            if p:
                g.text(
                    x + 84,
                    814,
                    f"同一格    {p}  ·  {v['cell_z']:.3f} m  ·  {v['cell_az']:.3f}°    /    kW/m²",
                    22,
                    WHITE,
                    True,
                )
                g.pair(x + 84, 866, "入射 FD", number(v["cell_fd"], 3))
                g.pair(
                    x + 292,
                    866,
                    "复核线",
                    number(None if v["cell_afd"] is None else v["cell_afd"] * s["check"], 3),
                )
                g.pair(x + 498, 866, f"{count} 面贡献", number(v["cell_group"], 3), color=col)
                left = v["cell_margin"]
                g.pair(
                    x + 696,
                    866,
                    "同格余量",
                    number(left, 3, True),
                    color=RED if left is not None and left < 0 else col,
                )
            else:
                g.pair(x + 84, 848, "复核余量", "—")
                g.text(x + 375, 884, "热工状态无法评估", 25, RED)
    elif phase < 54:
        g.title("05", "回到起始镜单，继续复核两条盐路", "到位后继续计算下游温度与恢复状态", 737)
        g.box(54, 803, 917, 160)
        g.pair(88, 851, "在投定日镜", number(row["online"], 0), "面", TEAL)
        g.pair(372, 851, "A 路出口 · W8", number(row["a"]), "°C")
        g.pair(662, 851, "B 路出口 · E8", number(row["b"]), "°C")
    else:
        nominal = [r for r in cfg["samples_grid"] if r["nominal"] and r["dt"] == m["fine_dt"]]
        margin = {r["branch"]: r["min_left"] for r in nominal}
        samples = [r for r in cfg["samples_grid"] if r["branch"] == "aps" and r["dt"] == m["fine_dt"]]
        failed = [number(r["kg"], 0) for r in samples if not r["passed"]]
        g.box(54, 540, 1135, 432)
        g.text(
            94,
            596,
            "全事件最小复核余量    /    " + number(s["cfg"]["inventory"], 0) + " kg/屏",
            31,
            WHITE,
            True,
        )
        for x, k, col in ((94, "fixed", AMBER), (572, "aps", TEAL)):
            g.text(x, 664, "到位切换" if k == "fixed" else "平滑改瞄", 26, col, True)
            v = margin.get(k)
            g.text(x, 733, number(v, 3, True), 57, RED if v is not None and v < 0 else col, True, True)
            g.text(x + 285, 746, "kW/m²", 24, SUB)
        g.line([(94, 794), (1148, 794)], LINE)
        g.text(
            94,
            845,
            "最小时间步长 " + str(m["fine_dt"]) + " s    /    逐格复核整圈 16 屏与两条盐路",
            25,
            WHITE,
        )
        g.text(
            94,
            914,
            ("未通过的模拟库存    " + "、".join(failed) + " kg/屏")
            if failed
            else "所列库存通过离散复核，设备响应仍待核准",
            24,
            AMBER,
        )


def film_frame(scene, folder, rows, cfg, i, *, proof=None, engineering_overlay=None):
    row = rows[i]
    n = cfg["duration"] * cfg["fps"]
    phase = i / max(n - 1, 1) * 60
    width = cfg["width"]
    height = width * 9 // 16

    def open_raw(ix):
        with Image.open(folder / "raw" / f"{ix:06}.png" if proof is None else proof) as file:
            im = file.convert("RGB")
            return (
                im if im.size == (width, height) else im.resize((width, height), Image.Resampling.LANCZOS)
            )

    orig = open_raw(i + 1)
    if cfg.get("presentation") != "v5":
        orig = ImageEnhance.Color(orig).enhance(1.11)
    show = orig.copy()
    g = Graphic(show)
    g.text(58, 57, "哈密一期    /    镜场仿真", 25, WHITE, True, shade=True)
    g.text(1864, 1018, "模拟场景  ·  设备外观与光路为示意", 22, WHITE, anchor="rm", shade=True)
    im = orig
    if row.get("reference"):
        compare = rows[row["reference"] - 1]
        if (
            compare["video_frame"] != row["video_frame"]
            or compare["sim_s"] != row["sim_s"]
            or compare["branch"]
            != ("fixed" if scene.data.get("pacing") or scene.data.get("motion") else "hold")
            or compare["run_id"] != scene.data["id"]
        ):
            raise ValueError("双窗口时钟或运行编号不匹配")
        left = ImageEnhance.Color(open_raw(row["reference"])).enhance(1.11)
        im = Image.new("RGB", (width, height))
        x = width // 4
        im.paste(left.crop((x, 0, x + width // 2, height)), (0, 0))
        im.paste(orig.crop((x, 0, x + width // 2, height)), (width // 2, 0))
    g = Graphic(im)
    s = scene.data
    b = s["branches"][row["branch"]]
    result = b["summary"]
    t = row["sim_s"]
    command = b["commands"][0] if b["commands"] else None
    d = next((v for v in reversed(b["decisions"]) if v["issue"] <= t), None)
    hdr = cfg["style"] == "story"
    paired_clock = hdr and s.get("pacing")
    motion = hdr and s.get("motion")
    g.box(54, 44, 602, 68, r=9)
    g.text(82, 77, "哈密一期", 29, WHITE, True)
    v5 = cfg.get("presentation") == "v5"
    recorded = cfg.get("recording")
    g.text(230, 77, "APS  5.0" if v5 else "APS  4.0", 25, TEAL, True, True)
    g.line([(393, 62), (393, 94)], LINE)
    g.text(419, 77, "虚拟实时封存" if recorded else "封存工程算例" if v5 else "内部工程仿真", 24, SUB)
    g.box(1500, 44, 366, 68, r=9)
    g.text(1527, 77, "北京时间" if recorded else "事件时钟", 23, SUB)
    g.text(1839, 77, row["sample_beijing"][11:19] if recorded else number(t, 2) + " s",
           30, TEAL, True, True, "rm")
    if hdr and phase < 5:
        g.box(54, 632, 765, 292)
        g.text(92, 688, "HAMI    /    SOLAR FIELD   +   RECEIVER", 20, TEAL, True, True)
        g.text(
            89, 783, "回瞄途中" if motion else "分秒之间" if paired_clock else "云散之前", 83, WHITE, True
        )
        intro = (
            "同一组动作，能否通过五档盐库存复核？"
            if s["cfg"].get("guard_inventory")
            else "同一片云，哪些定日镜可以继续投入？"
        )
        if paired_clock:
            intro = "同一组 " + number(paired_clock["mirrors"], 0) + " 面镜，何时调整、何时恢复？"
        if motion:
            intro = "镜子还在转动，受热面还剩多少余量？"
        g.text(94, 871, intro, 30, SUB)
    elif hdr and phase < 10:
        g.title(
            "01",
            "晴空基准镜单",
            s["cfg"]["time"][:10] + "   /   " + s["scenario"]["code"] + "   /   双盐路串联",
            623,
        )
        g.box(54, 802, 855, 160)
        g.pair(88, 849, "在投定日镜", number(row["online"], 0), "面", TEAL)
        g.pair(338, 849, "吸收功率", number(row["mw"]), "MW")
        g.pair(619, 849, "入射峰值", number(row["fd"], 1), "kW/m²")
    elif hdr and phase < 22:
        f = scene.frame(row["branch"], t)
        covered = int(np.count_nonzero(f["mask"] & (f["tau"] < 0.95)))
        g.title("02", "云影经过镜场", "云下在投按逐镜透过率低于 95% 统计", 637)
        g.box(54, 803, 899, 160)
        g.pair(88, 851, "云下在投", number(covered, 0), "面", TEAL)
        g.pair(370, 851, "镜场平均 DNI", number(np.mean(f["dni"]), 1), "W/m²")
        g.pair(668, 851, "吸收功率", number(row["mw"]), "MW")
    elif motion:
        movement_story(g, s, cfg, phase, row, compare if row.get("reference") else None)
    elif hdr and phase < 35:
        h = d["hold"] if d else {}
        first = h.get("first")
        g.title(
            "03",
            "云散前的窗口预测",
            ("对照预测发布于事件 " + number(d["issue"], 0) + " s，以下为该批次预演")
            if d
            else "当前回放没有已发布预测",
            716,
        )
        if d:
            g.chart(d.get("fixed"), s["check"], t)
        if first is not None:
            g.explanation(
                "若保持这张镜单，"
                + str(h.get("first_constraint") or "约束")
                + "预计在 "
                + number(first)
                + " 秒触线",
                "整窗最小复核余量 "
                + number(h["min_left"], 3, True)
                + " kW/m²     /     "
                + ("跨库存最高出口盐温 " if h.get("checked_kg") else "最高出口盐温 ")
                + number(max(h["peak_a"], h["peak_b"]))
                + " °C     /     预测窗口 "
                + str(s["horizon"])
                + " 秒",
            )
        else:
            g.explanation(
                "预测窗口内未检出越线" if h.get("passed") else "本轮暂无有效判定",
                "保持方案仍需逐格检查入射热流、动态允许值和双路出口盐温。",
            )
    elif hdr and phase < 50:
        g.line([(960, 0), (960, 1080)], (247, 248, 255, 170), 2)
        g.box(725, 54, 470, 55, r=8)
        g.text(
            960,
            80,
            "04    同一批镜子的两次排程" if paired_clock else "04    相同云影下的两种选择",
            24,
            WHITE,
            True,
            anchor="mm",
        )
        for offset, name, data in [
            (0, "原发令时机" if paired_clock else "原方案保持", compare),
            (960, "重排后" if paired_clock else "智能 APS", row),
        ]:
            g.box(54 + offset, 148, 344, 74)
            g.text(81 + offset, 185, name, 30, TEAL if offset else WHITE, True)
            g.box(offset + 54, 770, 852, 175)
            g.pair(offset + 83, 817, "在投定日镜", number(data["online"], 0), "面")
            g.pair(
                offset + 346,
                817,
                "最小复核余量",
                number(data["margin"], 2, True) if data["valid"] else "—",
                "kW/m²",
                TEAL if data["valid"] and data["margin"] >= 0 else RED,
            )
            g.pair(
                offset + (610 if paired_clock else 657),
                817,
                "W8 出口" if paired_clock else "A 路出口",
                number(data["a"], 3 if paired_clock else 1),
                "°C",
                RED if data["a"] > 565 else WHITE,
            )
            if paired_clock:
                packets = s["branches"][data["branch"]]["commands"]
                active = sum(c["effective"] <= t for c in packets)
                request = "、".join(str(x) for x in paired_clock["requests" if offset else "original"])
                label = (
                    "请求 " + request + " s" if request else "未发令"
                ) + f"    /    已生效 {active} / {len(packets)} 批"
            else:
                label = "同一时刻  /  相同日照、泵响应和初始盐温"
            g.text(offset + 83, 916, label, 22 if paired_clock else 20, SUB)
        if paired_clock:
            p = paired_clock["params"]
            g.box(618, 953, 684, 52, r=8)
            g.text(
                960,
                978,
                f"{p['capacity']} 面 / {p['spacing']} s　·　{paired_clock['display_kg']:g} kg/屏　·　出口筛查线 565 °C",
                23,
                AMBER,
                anchor="mm",
            )
        elif command and t >= command["request"]:
            txt = (
                "请求 "
                + number(command["request"], 0)
                + " s   /   生效 "
                + number(command["effective"], 0)
                + " s"
            )
            g.box(659, 953, 602, 52, r=8)
            g.text(960, 978, txt, 24, AMBER, anchor="mm")
    elif hdr:
        if phase < 54:
            if paired_clock:
                x = cfg["refinement"]
                g.title(
                    "05",
                    "同一组镜的两路最不利出口温度",
                    "原时机 "
                    + number(x["fixed"]["peak_c"], 3)
                    + " °C    /    重排 "
                    + number(x["aps"]["peak_c"], 3)
                    + " °C",
                    774,
                )
            else:
                g.title("05", "复核后再恢复", "先核对两条串联盐路，再决定能否回投", 674)
            g.box(54, 803, 893, 160)
            g.pair(88, 851, "在投定日镜", number(row["online"], 0), "面", TEAL)
            g.pair(364, 851, "A 路出口", number(row["a"]), "°C")
            g.pair(650, 851, "B 路出口", number(row["b"]), "°C")
        else:
            review = cfg.get("refinement")
            passed = result["passed"] and (not review or review["aps"]["passed"])
            eligible = passed and (not review or review["conservative"]["passed"])
            gain = result.get("gain_mwh") if eligible else None
            base = s["branches"]["conservative"]["summary"]
            g.box(54, 558, 1056, 418)
            g.text(
                93, 619, "全事件复核    /    " + number(s["end"] - s["start"], 0) + " 秒", 31, WHITE, True
            )
            g.text(
                93,
                707,
                ("+" if gain is not None and gain > 0 else "") + number(gain, 4) + " MWh(th)"
                if gain is not None
                else "收益不可比",
                62,
                TEAL,
                True,
            )
            g.text(
                94,
                781,
                "相对模拟预撤 "
                + number(s["cfg"]["reserve"] * 100, 1)
                + "% 的吸收热量差    ·    不代表现场收益",
                26,
                SUB,
            )
            g.line([(94, 821), (1066, 821)], LINE)
            g.text(
                94,
                862,
                "最低保留镜数    "
                + number(base["min_online"], 0)
                + " 面（保守）    /    "
                + number(result["min_online"], 0)
                + " 面（APS）",
                25,
                WHITE,
            )
            paired = b.get("inventory") or []
            robust = s["cfg"].get("guard_inventory")
            peak = max(result["peak_a"], result["peak_b"])
            qualifier = "名义库存 " + number(s["cfg"]["inventory"], 0) + " kg/屏"
            if robust and paired:
                qualifier = "联合校核 " + str(len(paired)) + " 档库存"
                peak = max(max(v["peak_a"], v["peak_b"]) for v in paired)
            if review:
                peak = review["aps"]["peak_c"]
                qualifier += " · 加密"
            g.text(
                94,
                920,
                qualifier
                + "   /   峰温 "
                + number(peak, 3)
                + " °C   /   "
                + ("模型通过" if passed else "未通过"),
                24,
                AMBER,
            )
            samples = cfg.get("samples_grid", [])
            if robust and paired and samples:
                # The scene shows nominal temperatures. This separately
                # labelled panel contains complete, unedited sensor scenarios.
                rows_aps = [r for r in samples if r["branch"] == "aps"]
                kg = sorted(set(r["kg"] for r in rows_aps))
                steps = sorted(set(r["dt"] for r in rows_aps), reverse=True)[-3:]
                g.box(1150, 558, 716, 418)
                g.text(1184, 612, "同一镜单  /  最高出口温度  °C", 29, WHITE, True)
                g.text(1184, 674, "kg/屏", 22, SUB)
                for j, dt in enumerate(steps):
                    g.text(1440 + 154 * j, 674, format(dt, "g") + " s", 21, SUB, mono=True, anchor="mm")
                for i, m in enumerate(kg[:6]):
                    y = 722 + 42 * i
                    g.text(1184, y, number(m, 0), 23, WHITE, mono=True)
                    for j, dt in enumerate(steps):
                        r = next(r for r in rows_aps if r["dt"] == dt and r["kg"] == m)
                        g.text(
                            1440 + 154 * j,
                            y,
                            number(max(r["peak_a"], r["peak_b"]), 3),
                            24,
                            TEAL if r["passed"] else RED,
                            True,
                            True,
                            "mm",
                        )
    else:
        verdict = ("原始逐秒样本" if recorded else
                   "本事件模型通过" if result["passed"] else "本事件未通过完整复核")
        if engineering_overlay is not None:
            engineering_overlay(im, scene, row)
        else:
            g.title(
                "V5" if v5 else "V4",
                result["title"],
                s["scenario"]["code"]
                + "   /   "
                + str(s["origin"])
                + "   /   "
                + verdict,
                680,
            )
        g.box(54, 803, 1330, 160)
        g.pair(86, 851, "在投镜数", number(row["online"], 0), "面", TEAL)
        g.pair(346, 851, "吸收功率", number(row["mw"]), "MW")
        g.pair(
            606,
            851,
            "最小复核余量",
            number(row["margin"], 2, True) if row["valid"] else "—",
            "kW/m²",
            RED if not row["valid"] or row["margin"] < 0 else TEAL,
        )
        g.pair(958, 851, "A / B 出口盐温", number(row["a"], 1) + " / " + number(row["b"], 1), "°C")
    g.text(55, 1014, s["id"] + "    /    CAM " + str(row["camera"]), 20, WHITE, mono=True, shade=True)
    g.text(1864, 1014, NOTE, 21, WHITE, anchor="rm", shade=True)
    g.progress((i + 1) / n)
    return im, show


def probe(path, count, cfg):
    p = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    d = json.loads(p.stdout)
    v = next(s for s in d["streams"] if s["codec_type"] == "video")
    a = next(s for s in d["streams"] if s["codec_type"] == "audio")
    if (
        v["width"] != cfg["width"]
        or v["height"] != cfg["width"] * 9 // 16
        or int(v["nb_frames"]) != count
        or abs(float(d["format"]["duration"]) - cfg["duration"]) > 0.08
        or a["codec_name"] != "aac"
        or v["codec_name"] != "h264"
    ):
        raise ValueError("输出视频流与时钟不匹配")
    return dict(
        width=v["width"],
        height=v["height"],
        count=count,
        duration=d["format"]["duration"],
        codec=v["codec_name"],
        audio=a["codec_name"],
    )


def encode(scene, folder, rows, cfg, notify, *, engineering_overlay=None):
    limit("video")
    n = cfg["fps"] * cfg["duration"]
    if len(rows) < n:
        raise ValueError("时钟短于预期成片")
    music = folder / "score.wav"
    soundtrack(music, cfg["duration"])
    w = cfg["width"]
    h = w * 9 // 16
    outputs = ["engineering", "show"]
    processes = []
    proof = Image.new("RGB", (1440, 1080))
    grabs = np.linspace(0, n - 1, 12, dtype=int).tolist()
    with (folder / "encode.log").open("ab") as log:
        try:
            for name in outputs:
                command = [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-threads",
                    "1",
                    "-filter_threads",
                    "1",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-video_size",
                    f"{w}x{h}",
                    "-framerate",
                    str(cfg["fps"]),
                    "-i",
                    "-",
                    "-i",
                    str(music),
                    "-map_metadata",
                    "-1",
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
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-movflags",
                    "+faststart",
                    "-shortest",
                    str(folder / (name + ".tmp.mp4")),
                ]
                processes.append(subprocess.Popen(command, stdin=subprocess.PIPE, stdout=log, stderr=log))
            for i in range(n):
                if i % 24 == 0:
                    notify(f"合成双版本 · {i} / {n}")
                    ensure_capacity(folder, 1.0)
                    if (folder / ".pause").exists():
                        return
                im, show = film_frame(scene, folder, rows, cfg, i, engineering_overlay=engineering_overlay)
                if i in grabs:
                    j = grabs.index(i)
                    proof.paste(
                        im.resize((480, 270), Image.Resampling.LANCZOS), ((j % 3) * 480, (j // 3) * 270)
                    )
                for proc, pic in zip(processes, (im, show)):
                    proc.stdin.write(pic.tobytes())
            for proc in processes:
                proc.stdin.close()
            if any(proc.wait() != 0 for proc in processes):
                raise RuntimeError("H.264 编码未完成")
        finally:
            for proc in processes:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
    checks = {}
    for name in outputs:
        path = folder / (name + ".tmp.mp4")
        checks[name] = probe(path, n, cfg)
        path.replace(folder / (name + ".mp4"))
    proof.save(folder / "storyboard.jpg", quality=95)
    write(folder / "probe.json", checks)
