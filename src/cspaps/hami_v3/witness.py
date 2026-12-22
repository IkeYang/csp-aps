"""Off-grid incident flux checks. These points have no area or energy weight."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit

from ..receiver import panel_of, surface_normal, surface_point
from .afd import ALL, audit
from .common import key, location, masked

MAX_POINTS = 48000


@dataclass(frozen=True)
class Witness:
    azimuth_deg: np.ndarray
    z: np.ndarray
    u: np.ndarray
    points: np.ndarray
    normals: np.ndarray
    panel: np.ndarray
    reason: np.ndarray
    step: float

    @property
    def cell_z(self):
        return self.z

    def project(self, b):
        return _project(self.points, self.normals, b.aim, b.t, b.sigma, b.power)


@njit(cache=True, nogil=True)
def _project(xyz, normals, aims, rays, sigma, power):
    """Direct Gaussian projection in float64. No centre interpolation or tail cutoff."""
    flux = np.zeros(len(xyz))
    for i in range(len(power)):
        if power[i] == 0.0:
            continue
        tx, ty, tz = rays[i]
        rho = math.hypot(tx, ty)
        if rho == 0:
            continue
        ux, uy = ty / rho, -tx / rho
        inv = 0.5 / (sigma[i] * sigma[i])
        scale = power[i] * inv / (math.pi * 1000.0)
        for j in range(len(xyz)):
            cos = -(tx * normals[j, 0] + ty * normals[j, 1])
            if cos <= 0:
                continue
            dx, dy, dz = xyz[j, 0] - aims[i, 0], xyz[j, 1] - aims[i, 1], xyz[j, 2] - aims[i, 2]
            u = ux * dx + uy * dy
            v = rho * dz + tz * (uy * dx - ux * dy)
            flux[j] += scale * cos * math.exp(-inv * (u * u + v * v))
    return flux


def points(rec, sc, *, aims=None, grids=(), fields=(), density=1):
    """Polar seams and exact CSV u values, independent of the mesh origin.

    A second lattice passes through vertices of the primary grid, locally at
    every screen extremum. Keep u itself: subtracting ~200 m loses precision
    at the edge of a very thin forbidden band.
    """
    parts = []

    def add(az, u, reason):
        a, h = np.broadcast_arrays(np.asarray(az, float), np.asarray(u, float))
        parts.append((a.ravel() % 360.0, np.clip(h.ravel(), 0.0, 1.0), reason))

    step = 360.0 / (192 * density)
    width = 360.0 / rec.n_panels
    start = rec.panel_start_azimuth_deg
    seams = start + width * np.arange(rec.n_panels)
    # One-sided values less than 2 nm from each physical seam. Never average
    # across it. Include the exact north line on its half-open screen.
    sides = (seams[:, None] + np.array([-1.0e-8, 0.0])).ravel()
    add(sides[:, None], np.linspace(0, 1, 48 * density + 1), "seam")
    add((start + step * np.arange(192 * density))[:, None], [0.0, 0.5, 1.0], "edge")
    for name, rows in sc.table.items():
        knots = np.asarray(rows)[:, 0]
        mid = (knots[:-1] + knots[1:]) / 2
        d = np.diff(knots) / 4
        h = np.unique(np.r_[knots, mid, mid - d, mid + d])
        lo = start + width * ALL.index(name)
        az = lo + np.r_[-1.0e-8, np.linspace(0, width, 24 * density + 1), width - 1.0e-8]
        if len(h) * len(az) > MAX_POINTS:
            raise ValueError("折点检查超过空间复核预算，禁止发布")
        add(az[:, None], h, "csv")
    if aims is not None and len(aims):
        a = np.unique(np.asarray(aims), axis=0)
        az = np.degrees(np.arctan2(a[:, 0] - rec.center[0], a[:, 1] - rec.center[1]))
        u = (a[:, 2] - rec.bottom) / rec.height
        add(az, u, "aim")
        if len(a) < 512:
            add(
                az[:, None] + np.array([-1, 1, 0, 0]) * step / 4,
                u[:, None] + np.array([0, 0, -1, 1]) / (192 * density),
                "spot",
            )
    for g, q in zip(grids, fields):
        ny, nx = g.shape
        p = np.asarray(q).reshape(ny, nx)
        # Half-cell offsets around local peaks, including azimuth wrap.
        local = (p > 0) & (p >= np.roll(p, 1, axis=1)) & (p > np.roll(p, -1, axis=1))
        local[1:] &= p[1:] >= p[:-1]
        local[:-1] &= p[:-1] > p[1:]
        iz, ix = np.where(local)
        da, dh = np.meshgrid(np.arange(-1, 2) * 180 / nx, np.arange(-1, 2) * 0.5 / ny)
        add(
            g.azimuth_deg[ix, None] + da.ravel(), (g.z[iz, None] - rec.bottom) / rec.height + dh.ravel(), "peak"
        )
    a = np.concatenate([p[0] for p in parts])
    h = np.concatenate([p[1] for p in parts])
    why = np.repeat([p[2] for p in parts], [len(p[0]) for p in parts])
    if len(a) > MAX_POINTS * 2 or not np.isfinite(a + h).all():
        raise ValueError("空间复核点无效或预算不足，禁止发布")
    _, ix = np.unique(np.c_[a, h], axis=0, return_index=True)
    if len(ix) > MAX_POINTS:
        raise ValueError("空间复核预算不足，禁止发布")
    az, u = a[ix], h[ix]
    z = rec.bottom + rec.height * u
    return Witness(az, z, u, surface_point(rec, az, z), surface_normal(az), panel_of(rec, az), why[ix], step)


def contributions(b, p, i):
    """One point, one value per mirror, kW/m²."""
    d = p.points[i] - b.aim
    r = np.linalg.norm(d - (d * b.t).sum(axis=1)[:, None] * b.t, axis=1)
    c = np.maximum(0.0, -b.t @ p.normals[i])
    return b.power * c / (2000 * np.pi * b.sigma**2) * np.exp(-0.5 * (r / b.sigma) ** 2)


def bound(b, p, i, rec, radius):
    """Conservative Gaussian FD upper bound on a local surface disc.

    Orthogonal projection is 1-Lipschitz and the normal rotates by at most
    radius / receiver radius. This bounds FD only, not interpolated AFD.
    """
    d = p.points[i] - b.aim
    r = np.linalg.norm(d - (d * b.t).sum(axis=1)[:, None] * b.t, axis=1)
    c = np.clip(-b.t @ p.normals[i] + radius / rec.radius, 0.0, 1.0)
    hi = b.power * c / (2000 * np.pi * b.sigma**2) * np.exp(-0.5 * (np.maximum(0.0, r - radius) / b.sigma) ** 2)
    return float(hi.sum())


def inspect(s, sc, beams, on, temp, flow, grids, fields):
    b = masked(beams, on)
    rec = s.model.rec
    p = points(rec, sc, aims=b.aim[on], grids=grids, fields=fields)
    q = p.project(b)
    limits = sc.shape(p.panel, p.u) * sc.correction(temp, flow)[p.panel]
    row = audit(q, limits, sc, p)
    i = row["left_cell"]
    f = contributions(b, p, i)
    ids = getattr(getattr(s.model, "field", None), "ids", np.arange(len(on)))
    top = np.argsort(-f, kind="stable")[:8]
    row.update(
        min_limit=float(limits.min()),
        max_limit=float(limits.max()),
        points=len(q),
        sample_id=key(p.azimuth_deg, p.u, limits),
        detail=dict(
            **location(p, i),
            source=sc.cfg["source"],
            sourceId=sc.id,
            fd=float(q[i]),
            limit=float(limits[i]),
            check=float(sc.check * limits[i]),
            forbidden=bool(sc.forbidden(p.panel[i], p.u[i])),
            upperFD1mm=bound(b, p, i, rec, 0.001),
            contributors=[dict(id=int(ids[j]), kw_m2=float(f[j])) for j in top if f[j] > 0],
        ),
        coverage="离散复核，屏缝、边缘、折点、瞄点及局部峰邻域。1 mm 界仅限最紧点附近 FD，未证明连续域",
    )
    return row


def combine(row, other):
    """Merge witnesses into the verdict, never the integral or mesh arrays."""
    row.update(witness=other, grid_only_left=row["left"], grid_only_pass=row["check_pass"])
    for name in ("work_pass", "check_pass", "afd_pass"):
        row[name] = bool(row[name] and other[name])
    for name in ("forbidden", "check_violations", "zero_incident"):
        row[name] += other[name]
    for name in ("q", "afd_ratio", "work_ratio", "check_ratio", "work_left", "left", "raw_left"):
        v = other[name]
        if v is not None and (row[name] is None or (v < row[name] if name.endswith("left") else v > row[name])):
            row[name] = v
            for k in ("panel", "az_deg", "z_m", "cell", "reason"):
                row[name + "_" + k] = other[name + "_" + k]
            row[name + "_space"] = "witness"
        else:
            row[name + "_space"] = "grid"
    row["raw_min_kw"] = min(row["raw_min_kw"], other["min_limit"])
    row["raw_max_kw"] = max(row["raw_max_kw"], other["max_limit"])
