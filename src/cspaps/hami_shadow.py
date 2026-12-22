"""Joint optical review of a complete Hami layout, in metres, ENU.

The mirror rectangles here are the equivalent optical apertures. A parked
unit remains a physical blocker. No back-projection of visual brightness.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit

from .shading import grid_offsets, mirror_frames, mirror_points, ray_hits_structure


@dataclass(frozen=True)
class Review:
    version: str = "joint-rect/1"
    samples: int = 8
    tower: bool = True
    park: str = "horizontal"

    def __post_init__(self):
        if self.park != "horizontal" or type(self.samples) is not int or not 1 <= self.samples <= 64:
            raise ValueError("停放姿态或光学采样配置无效")


ENGINEERING = Review()


@dataclass(frozen=True)
class Visibility:
    combined: np.ndarray
    tower: np.ndarray
    shading: np.ndarray
    blocking: np.ndarray
    config: Review


@njit(cache=True, nogil=True)
def _hit(i, j, mode, d, xyz, normals, ew, eh, hw, hh, uv, flags):
    dx, dy, dz = d
    nx, ny, nz = normals[j]
    den = dx * nx + dy * ny + dz * nz
    if abs(den) <= 1.0e-12:
        return
    x = xyz[i, 0] - xyz[j, 0]
    y = xyz[i, 1] - xyz[j, 1]
    z = xyz[i, 2] - xyz[j, 2]
    for k in range(len(uv)):
        if flags[i, k] & mode:
            continue
        u, v = uv[k]
        ox = x + u * ew[i, 0] + v * eh[i, 0]
        oy = y + u * ew[i, 1] + v * eh[i, 1]
        oz = z + u * ew[i, 2] + v * eh[i, 2]
        s = -(ox * nx + oy * ny + oz * nz) / den
        if s <= 1.0e-6:
            continue
        a, b, c = ox + s * dx, oy + s * dy, oz + s * dz
        if (
            abs(a * ew[j, 0] + b * ew[j, 1] + c * ew[j, 2]) <= hw
            and abs(a * eh[j, 0] + b * eh[j, 1] + c * eh[j, 2]) <= hh
        ):
            flags[i, k] |= mode


@njit(cache=True, nogil=True)
def _corridors(xyz, normals, sun, rays, ew, eh, hw, hh, uv, on):
    """Visit bins along both outgoing rays, with a conservative bounding tube.

    A possible intersection requires distance to the centre ray <= the sum
    of the two circumradii. Bin tests only exclude impossible pairs. Along
    intervals are half-open, so a neighbour is projected at most once.
    """
    n = len(xyz)
    diag = 2 * math.hypot(hw, hh) + 1.0e-8
    cell = 2 * diag
    xmin, ymin = xyz[:, 0].min(), xyz[:, 1].min()
    xmax, ymax, zmax = xyz[:, 0].max(), xyz[:, 1].max(), xyz[:, 2].max()
    zmin = xyz[:, 2].min()
    nx, ny = int((xmax - xmin) / cell) + 1, int((ymax - ymin) / cell) + 1
    span = math.sqrt((xmax - xmin) ** 2 + (ymax - ymin) ** 2 + (zmax - zmin) ** 2) + diag
    if nx * ny > 10_000_000:
        raise ValueError("镜场范围异常")
    bins = np.full((nx, ny), -1, np.int32)
    heights = np.full((nx, ny), -np.inf)
    after = np.empty(n, np.int32)
    for j in range(n):
        col = int((xyz[j, 0] - xmin) / cell)
        row = int((xyz[j, 1] - ymin) / cell)
        after[j] = bins[col, row]
        bins[col, row] = j
        heights[col, row] = max(heights[col, row], xyz[j, 2])
    flags = np.zeros((n, len(uv)), np.uint8)
    for i in range(n):
        if not on[i]:
            continue
        x, y, z = xyz[i]
        for mode in (1, 2):
            d = sun if mode == 1 else rays[i]
            dx, dy, dz = d
            maximum = min(span, (zmax - z + diag) / dz) if dz > 0.0 else span
            begin = -diag
            while begin < maximum:
                end = min(begin + cell, maximum)
                xa, xb = x + dx * begin - xmin, x + dx * end - xmin
                ya, yb = y + dy * begin - ymin, y + dy * end - ymin
                bottom = z + min(dz * begin, dz * end) - diag
                for col in range(
                    max(0, int((min(xa, xb) - diag) / cell)), min(nx, int((max(xa, xb) + diag) / cell) + 1)
                ):
                    for row in range(
                        max(0, int((min(ya, yb) - diag) / cell)), min(ny, int((max(ya, yb) + diag) / cell) + 1)
                    ):
                        if heights[col, row] < bottom:
                            continue
                        j = bins[col, row]
                        while j >= 0:
                            if j != i:
                                a, b, c = xyz[j, 0] - x, xyz[j, 1] - y, xyz[j, 2] - z
                                along = a * dx + b * dy + c * dz
                                if (
                                    begin <= along < end
                                    and a * a + b * b + c * c - along * along <= diag * diag
                                ):
                                    _hit(i, j, mode, d, xyz, normals, ew, eh, hw, hh, uv, flags)
                            j = after[j]
                begin = end
    return flags


def visibility(xyz, normals, sun, rays, hel, rec, *, on=None, review=ENGINEERING):
    """Union at each midpoint. Shade includes tower. Blocking is conditional."""
    xyz, normals, sun, rays = (np.ascontiguousarray(x, dtype=np.float64) for x in (xyz, normals, sun, rays))
    count = len(xyz)
    if on is None:
        on = np.ones(count, bool)
    on = np.asarray(on, bool)
    if (
        on.shape != (count,)
        or xyz.shape != (count, 3)
        or normals.shape != xyz.shape
        or rays.shape != xyz.shape
        or sun.shape != (3,)
        or not np.isfinite(xyz).all()
        or not np.isfinite(normals).all()
        or not np.isclose(np.linalg.norm(sun), 1.0, atol=1.0e-8, rtol=0)
        or not np.allclose(np.linalg.norm(rays, axis=1), 1.0, atol=1.0e-8, rtol=0)
    ):
        raise ValueError("联合遮挡需要全场有效坐标、状态和单位方向")
    if not on.any():
        return Visibility(np.ones(count), np.zeros(count), np.ones(count), np.ones(count), review)
    if not on.all():
        normals = normals.copy()
        normals[~on] = (0, 0, 1)
    ew, eh = mirror_frames(normals)
    offsets = grid_offsets(review.samples)
    uv = offsets * [hel.width, hel.height]
    flags = _corridors(xyz, normals, sun, rays, ew, eh, hel.width / 2, hel.height / 2, uv, on)
    tower = np.zeros(count)
    if review.tower and rec.tower_radius > 0:
        # The infinite vertical cylinder encloses both finite cylinders.
        x, y = (xyz[:, :2] - rec.center[:2]).T
        length = math.hypot(*sun[:2])
        r = max(rec.tower_radius, rec.radius) + hel.diagonal / 2
        possible = (
            ((np.abs(x * sun[1] - y * sun[0]) <= r * length) & (x * sun[0] + y * sun[1] <= r * length))
            if length
            else np.hypot(x, y) <= r
        )
        idx = np.flatnonzero(possible & on)
        if len(idx):
            samples = mirror_points(xyz[idx], ew[idx], eh[idx], hel, offsets)
            hit = ray_hits_structure(samples, sun, rec)
            tower[idx] = hit.mean(axis=1)
            flags[idx] |= hit.astype(np.uint8)
    combined = 1.0 - np.count_nonzero(flags, axis=1) / len(uv)
    shading = 1.0 - np.count_nonzero(flags & 1, axis=1) / len(uv)
    blocking = np.divide(combined, shading, out=np.ones(count), where=shading > 0)
    return Visibility(combined, tower, shading, blocking, review)
