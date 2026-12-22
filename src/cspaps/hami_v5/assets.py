"""Shared, display-only Hami mechanics. No landmarks or mirror positions live here.

The Blender interpreter and the web asset endpoint run these same builders.
Coordinates in the field remain signed ENU pivot coordinates. All dimensions
below the glazing, the pentagonal seams and the protective covers are replaceable
illustrations. No optical aperture is inferred from this surface.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

DIAMETER = 8.89
RADIUS = DIAMETER / 2
GAP = 0.010
GLASS = 0.004
AREA = 48.5
VERSION = "hami-enu/3"
TAU = math.tau
ANGLE = np.arange(5) * TAU / 5 + math.pi / 10
EDGE = RADIUS * np.stack([np.cos(ANGLE), np.sin(ANGLE)], axis=1)
# A horizontal elevation axis and a yaw-bearing frame avoid camera-facing poles.
DISH, FOOT, POST, YAW, JACK = range(5)
# Browser mid-tones (sRGB), Cycles metallic factor and microfacet roughness.
MATERIALS = (
    ("反射镀层", "c4d2d7", 0.94, 0.087),
    ("镀锌钢", "a5afb1", 0.49, 0.34),
    ("深灰背板", "738187", 0.32, 0.48),
    ("水泥基座", "b3aca1", 0.01, 0.89),
    ("传动箱", "49636c", 0.43, 0.35),
    ("密封胶", "212c33", 0.05, 0.72),
    ("磨光钢", "c5cace", 0.82, 0.22),
    ("防护漆", "bb7936", 0.25, 0.48),
    ("夹层玻璃边", "84b8b0", 0.48, 0.24),
    ("支承型钢", "5c676d", 0.47, 0.39),
)


def tower_envelope():
    """Replaceable shaft and crown profiles shared by all three renderers.

    The active cylinder itself is always built from the source receiver record.
    Axial ordinates for the crown are offsets above its top. Leave a full
    1.5 m at each end of that cylinder for the illustrative header enclosure.
    """
    return {
        "shaft": [
            [19, 0.4, 2, "grey", 18],
            [15.6, 2, 5, "white", 14],
            [13.6, 5, 167.5, "white", 7.54],
            [7.54, 167.5, 176.8, "white", 8.35],
            [8.35, 176.8, 184.6, "steel", 10.05],
            [9.89, 184.6, 189.5, "carbon", 8.92],
        ],
        "crown": [
            [8.29, 2.5, 7, "carbon", 7.45],
            [7.55, 7, 7.82, "grey", 6.45],
            [5.73, 7.82, 10.91, "white", 5.6],
            [5.7, 10.91, 11.48, "steel", 5.85],
            [5.7, 11.48, 12.1, "grey", 4.2],
        ],
        "platforms": [[8, 14.4], [167, 8.52], [176.8, 9.23], [184.6, 10.55], [189.45, 10.38]],
        "upperPlatforms": [[2.4, 9.43], [7.18, 8.5], [11.27, 6.48]],
        "beaconTop": 17.33,
        "basePad": 22,
    }


@lru_cache(maxsize=1)
def manifest():
    base = Path(__file__).resolve().parents[1]
    return {
        "schema": VERSION,
        "assetSha": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "paletteSha": hashlib.sha256((base / "data/twin5/scales.json").read_bytes()).hexdigest(),
        "axes": ["东 m", "北 m", "上 m"],
        "origin": "塔中心平面原点，转心相对标高，近似真北顺时针；不二次施加端板偏移",
        "identity": ["row_index", "mirror_id", "kks", "xyz", "available"],
        "frame": ["branch", "time", "sun", "on", "pose", "trans", "power", "sigma", "grid"],
        "attitude": "u = n × Up，v = n × u，n = normalize(日向 + 目标向)。停放水平为假设。",
        "camera": "ENU 米制眼位和目标，垂直视场角（度），偏航和仰角（弧度）",
        "tower": tower_envelope(),
        "receiver": {
            "structureHeightM": 18.690,
            "designActiveM": 15.69,
            "azimuth": "北起顺时针；第 0 行在下，E1 紧邻北缝东侧",
            "tubes": "管排示意，无核准管数、管径、节距或屏内流向",
        },
        "mirror": {
            "outerDiameterM": DIAMETER,
            "opticalAreaM2": AREA,
            "outlineAreaM2": 2.5 * RADIUS**2 * math.sin(TAU / 5),
            "glassM": GLASS,
            "nominalGapM": GAP,
            "nominalHeightM": 4.62,
            "design": "设计提资 · 五边形，十块直角三角镜及中间镜",
            "conflict": "单片 2.60 × 3.21 m 及 4.78 m² 与外接直径和总面积不能同时满足。"
            "外廓按规则内接五边形，中心截角和接缝近似，不改变等效光学面积。",
        },
        "assumptions": [
            "地基、锚栓、驱动、销轴、支架、塔身外形、平台及集箱包覆为可替换示意件",
            "地表为转心高程插值，远景高程仅服务展示。云体高度形状未标定",
            "按帧给定姿态与光照，不虚构在途轨迹或实测数据",
        ],
    }


def frame_seal(folder: Path, frame: int, origin: str) -> str:
    """Hash an atomic pair against its request and full-frame index.

    A GPU process may die between the PNG and coverage writes. Only a pair
    whose independent read agrees with the completed worker is reusable.
    """
    check = hashlib.sha256(f"{origin}/{frame}".encode("ascii"))
    for path in (folder / "raw" / f"{frame:06}.png", folder / "coverage" / f"screen-{frame:06}.png"):
        check.update(hashlib.sha256(path.read_bytes()).digest())
    return check.hexdigest()


def ground(terrain, xy):
    """Match the two triangles per 25 m terrain quad (diagonal SW to NE)."""
    t = np.asarray(terrain).reshape(129, 129).astype(float)
    uv = np.clip((np.asarray(xy)[..., :2] + 1600) / 25, 0, 128)
    i, j = np.moveaxis(np.minimum(uv.astype(int), 127), -1, 0)
    x, y = uv[..., 0] - i, uv[..., 1] - j
    return (
        t[j, i] * (1 - np.maximum(x, y))
        + t[j + 1, i + 1] * np.minimum(x, y)
        + t[j, i + 1] * np.maximum(x - y, 0)
        + t[j + 1, i] * np.maximum(y - x, 0)
    )


def normalized(v):
    return v / np.maximum(1e-12, np.linalg.norm(v, axis=-1, keepdims=True))


def axes(normal):
    u = np.cross(normal, [0.0, 0.0, 1.0])
    u[np.linalg.norm(u, axis=-1) < 1e-6] = [1.0, 0.0, 0.0]
    u = normalized(u)
    return u, np.cross(normal, u)


def transform(vertices, pivot, normal, grade):
    """Materialize shared local vertices in ENU for one mirror or a batch."""
    p = np.atleast_2d(pivot).astype(float)
    n = np.atleast_2d(normal).astype(float)
    z = np.atleast_1d(grade)
    u, v = axes(n)
    up = np.zeros_like(n)
    up[:, 2] = 1.0
    h = np.cross(up, u)
    out = np.empty((len(p), len(vertices), 3))
    for group in range(5):
        use = vertices[:, 3] == group
        if not use.any():
            continue
        a, b, d = (vertices[use, :3].T)[:, None, :, None]
        if group == DISH:
            o = a * u[:, None] + b * v[:, None] + d * n[:, None]
        elif group == FOOT:
            o = np.broadcast_to(np.stack([a, b, d], -1)[..., 0, :], (len(p), len(a[0]), 3)).copy()
            o[:, :, 2] += (z - p[:, 2])[:, None]
        elif group == POST:
            o = np.broadcast_to(np.stack([a, b, d], -1)[..., 0, :], (len(p), len(a[0]), 3)).copy()
            o[:, :, 2] = (1 - d[..., 0]) * (z - p[:, 2] + 0.32)[:, None] - d[..., 0] * 1.03
        elif group == YAW:
            o = a * u[:, None] + b * h[:, None] + d * up[:, None]
        else:
            # Telescoping elevation actuator from the yaw bracket to a
            # clevis fixed to the moving frame. Only its stroke varies.
            root = 0.7 * u - 0.37 * h - 1.13 * up
            tip = 0.7 * u - 1.37 * v - 0.29 * n
            length = tip - root
            o = (
                root[:, None]
                + a * u[:, None]
                + b * normalized(np.cross(length, u))[:, None]
                + d * length[:, None]
            )
        out[:, use, :] = p[:, None, :] + o
    return out


class Mesh:
    """Triangle list. No UV seam merges and no deformation between states."""

    def __init__(self):
        self.triangles = []

    def face(self, group, material, *points):
        for j in range(1, len(points) - 1):
            self.triangles.append([[*q, group, material] for q in (points[0], points[j], points[j + 1])])

    def tube(self, group, material, a, b, radius, sides=8, top=None, closed=True):
        a, b = np.array(a, float), np.array(b, float)
        axis = normalized(b - a)
        x = normalized(np.cross(axis, [1, 0, 0] if abs(axis[2]) > 0.94 else [0, 0, 1]))
        y = np.cross(axis, x)
        angles = np.arange(sides) * TAU / sides + math.pi / sides
        ring = np.cos(angles[:, None]) * x + np.sin(angles[:, None]) * y
        ra, rb = a + ring * radius, b + ring * (top if top is not None else radius)
        for k in range(sides):
            self.face(group, material, ra[k - 1], ra[k], rb[k], rb[k - 1])
        if closed:
            self.face(group, material, *ra[::-1])
            self.face(group, material, *rb)

    def z(self, group, material, radius, lo, hi, sides=12, x=0.0, y=0.0, **kw):
        self.tube(group, material, (x, y, lo), (x, y, hi), radius, sides, **kw)

    def array(self):
        return np.array(self.triangles, dtype="<f4").reshape(-1, 5)


def inset(poly, gap):
    """Offset each straight edge inwards by half the specified nominal gap."""
    a = np.array(poly)
    directions = normalized(np.roll(a, -1, axis=0) - a)
    inward = np.stack([-directions[:, 1], directions[:, 0]], axis=1)
    if np.sum((a[:, 0] * np.roll(a[:, 1], -1) - a[:, 1] * np.roll(a[:, 0], -1))) < 0:
        inward *= -1
    half = inward + np.roll(inward, 1, axis=0)
    return a + gap * 0.5 * half / np.sum(half * inward, axis=1)[:, None]


def panes():
    """Ten half-wedges clipped at a central pane. No assumed cant or curvature."""
    centre = EDGE * 0.116
    yield inset(centre, GAP)
    for k in range(5):
        m, g = 0.5 * (EDGE[k - 1] + EDGE[k]), 0.5 * (centre[k - 1] + centre[k])
        yield inset([centre[k - 1], EDGE[k - 1], m, g], GAP)
        yield inset([g, m, EDGE[k], centre[k]], GAP)


@lru_cache(maxsize=3)
def hardware(level=2):
    if level not in (0, 1, 2):
        raise ValueError("未知机械细节级别")
    x = Mesh()
    close = level == 2
    seg = [4, 8, 24][level]
    x.z(FOOT, 3, 0.525, -0.21, 0.36, seg, top=0.466, closed=level != 0)
    x.z(POST, 1, 0.202, 0.0, 1.0, seg, top=0.17, closed=level != 0)
    if level == 0:
        x.z(YAW, 9, 0.205, -1.08, -0.095, 4, closed=False)
        return x.array()

    x.z(FOOT, 9, 0.372, 0.36, 0.404, seg)
    x.z(FOOT, 1, 0.248, 0.404, 0.506, seg, top=0.198)
    x.z(YAW, 9, 0.279, -1.115, -0.945, seg)
    x.z(YAW, 4, 0.245, -0.943, -0.736, seg)
    x.z(YAW, 6, 0.253, -0.948, -0.914, seg)
    x.tube(YAW, 4, (-0.85, -0.268, -0.839), (0.85, -0.268, -0.839), 0.147, 6)
    for sign in (-1, 1):
        a = sign * 0.57
        x.tube(YAW, 1, (a, -0.27, -0.88), (a, -0.31, -0.347), 0.11, 4, top=0.083)
        x.tube(YAW, 9, (a, -0.335, -0.43), (a, -0.066, -0.106), 0.102, 6)
    x.tube(DISH, 6, (-0.85, 0, -0.173), (0.85, 0, -0.173), 0.087, seg)
    x.tube(DISH, 4, (-0.42, 0, -0.173), (0.42, 0, -0.173), 0.16, seg)
    for k in range(5):
        a, b = EDGE[k - 1], EDGE[k]
        x.tube(DISH, 9, (*a, -0.072), (*b, -0.072), 0.049, 4, closed=False)
        x.tube(DISH, 1, (*(0.985 * a), -0.094), (0, 0, -0.278), 0.065, 4, closed=False)
    if not close:
        return x.array()

    # Fixed plinth, eight flange bolts, taper ribs, rotary housing and pins.
    x.z(FOOT, 3, 0.66, -0.16, 0.104, 24, top=0.632)
    x.z(FOOT, 1, 0.37, 0.398, 0.424, 24)
    for k in range(8):
        a = TAU * k / 8
        u, v = math.cos(a), math.sin(a)
        x.z(FOOT, 6, 0.032, 0.42, 0.466, 6, 0.315 * u, 0.315 * v)
        x.z(FOOT, 9, 0.016, 0.465, 0.482, 6, 0.315 * u, 0.315 * v)
        x.face(FOOT, 1, (0.2 * u, 0.2 * v, 0.42), (0.31 * u, 0.31 * v, 0.42), (0.193 * u, 0.193 * v, 0.713))
        x.z(YAW, 6, 0.019, -0.92, -0.88, 6, 0.221 * u, 0.221 * v)
    x.tube(YAW, 4, (0, -0.21, -0.896), (0, -0.61, -0.896), 0.122, 12)
    x.tube(YAW, 7, (0, -0.57, -0.896), (0, -0.615, -0.896), 0.13, 12)
    x.tube(YAW, 4, (-0.7, -0.26, -0.98), (-0.7, -0.73, -0.98), 0.114, 14)
    x.tube(YAW, 9, (0.7, -0.27, -0.84), (0.7, -0.37, -1.13), 0.082, 6)
    # Service cover, grease caps and the two fixed fork cheeks. The pin
    # rotates with the dish. No measured cable routing is assumed.
    for sign in (-1, 1):
        x.tube(YAW, 1, (sign * 0.76, -0.263, -0.86), (sign * 0.76, 0, -0.173), 0.083, 6)
        x.tube(YAW, 4, (sign * 0.706, 0, -0.173), (sign * 0.818, 0, -0.173), 0.137, 16)
        x.tube(DISH, 6, (sign * 0.85, 0, -0.173), (sign * 0.879, 0, -0.173), 0.064, 10)
        for t in (-0.10, 0.10):
            x.tube(YAW, 6, (sign * 0.8, t, -0.173), (sign * 0.838, t, -0.173), 0.017, 6)
    for i in range(5):
        y = -0.33 - i * 0.06
        x.tube(YAW, 1, (-0.70, y, -0.98), (-0.70, y - 0.013, -0.98), 0.126, 10)
    x.z(JACK, 4, 0.073, 0, 0.61, 12)
    x.z(JACK, 6, 0.042, 0.604, 1.0, 10)
    x.z(JACK, 7, 0.077, 0.57, 0.621, 12)
    x.tube(DISH, 9, (0.54, -1.37, -0.29), (0.86, -1.37, -0.29), 0.076, 10)
    x.tube(DISH, 1, (0.7, -1.37, -0.286), (0.7, -1.37, -0.074), 0.06, 4)
    for s in (-1, 1):
        x.tube(DISH, 4, (s * 0.467, 0, -0.173), (s * 0.672, 0, -0.173), 0.126, 12)
        x.tube(DISH, 6, (s * 0.673, 0, -0.173), (s * 0.707, 0, -0.173), 0.119, 12)
        x.tube(DISH, 1, (s * 1.12, -0.33, -0.74), (s * 0.57, 0, -0.17), 0.062, 6)
        for y in (-1.0, 1.0):
            x.tube(DISH, 1, (s * 1.12, -0.33, -0.74), (s * 2.08, y * 1.74, -0.146), 0.053, 4)
    x.tube(DISH, 9, (-1.12, -0.33, -0.74), (1.12, -0.33, -0.74), 0.063, 4)
    for k in range(5):
        a, b = EDGE[k - 1], EDGE[k]
        mid = (a + b) * 0.5
        for frac in (0.31, 0.61, 0.858):
            x.tube(DISH, 1, (*(a * frac), -0.119), (*(b * frac), -0.119), 0.035, 4, closed=False)
        x.tube(DISH, 9, (*mid, -0.075), (*(0.15 * mid), -0.172), 0.044, 4)
        x.tube(DISH, 1, (*mid, -0.106), (*(a * 0.562), -0.183), 0.022, 4)
        x.tube(DISH, 6, (*(0.988 * a), -0.029), (*(0.988 * b), -0.029), 0.025, 4)
        for frac in (0.215, 0.785):
            c = a * frac + b * (1 - frac)
            x.tube(DISH, 6, (*c, -0.09), (*c, 0.012), 0.04, 6)
        # A separate, non-emissive laminated backing, outside rim and clips.
        x.face(DISH, 2, (*b, -0.028), (*a, -0.028), (0, 0, -0.028))
        x.face(DISH, 1, (*a, -0.029), (*b, -0.029), (*b, 0), (*a, 0))
    # Mechanical back-pan, electronics and a fixed conduit running down the mast.
    x.z(POST, 5, 0.014, 0.08, 0.966, 6, x=-0.212)
    for d in (0.17, 0.79):
        x.z(POST, 9, 0.23, d, d + 0.012, 12)
    for polygon in panes():
        x.face(DISH, 0, *[(*p, GLASS) for p in polygon])
        for k, b in enumerate(polygon):
            a = polygon[k - 1]
            x.face(DISH, 8, (*a, 0), (*b, 0), (*b, GLASS), (*a, GLASS))
    return x.array()


@lru_cache(maxsize=1)
def browser_library():
    meshes = []
    for level in range(3):
        part = hardware(level)
        tri = part[:, :3].reshape(-1, 3, 3).astype(float)
        normal = normalized(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
        arrays = np.column_stack([part, normal.repeat(3, axis=0)]).astype("<f4")
        meshes.append(base64.b64encode(arrays.tobytes()).decode("ascii"))
    payload = dict(manifest=manifest(), materials=MATERIALS, lods=meshes, edge=EDGE.tolist())
    return b"const HamiKit=" + json.dumps(payload, separators=(",", ":")).encode() + b";"


def location_digest(ids, xyz):
    """Same row order and binary64 pivots, independent of mutable day/run IDs."""
    coordinates = np.ascontiguousarray(xyz, dtype="<f8")
    if coordinates.shape != (len(ids), 3) or not np.isfinite(coordinates).all():
        raise ValueError("场景转心或镜号维度不一致")
    names = list(map(str, ids))
    if not names or any(not x.strip() for x in names) or len(set(names)) != len(names):
        raise ValueError("镜号不能为空或重复")
    labels = json.dumps(names, separators=(",", ":")).encode()
    return hashlib.sha256(labels + b"\n" + coordinates.tobytes()).hexdigest()
