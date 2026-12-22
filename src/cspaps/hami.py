"""Hami I optical responses, salt circuits and AFD-constrained mirror selection.

Power in MW, incident flux in W/m², flow per train in kg/s. The central ray
of every online heliostat in a sector hits its common setpoint exactly.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numba import njit
from scipy.optimize import linprog
from scipy.special import gammainc

from . import optics
from .hami_shadow import Review, Visibility, visibility
from .receiver import (ReceiverGrid, absorptivity_at, build_grid, heliostat_azimuth,
                       incident_limit_w_m2, panel_of, surface_normal, surface_point)

PANEL_NAMES = tuple([f"E{i}" for i in range(1, 9)] + [f"W{i}" for i in range(8, 0, -1)])
PANEL_INDEX = {name: i for i, name in enumerate(PANEL_NAMES)}
SERIES_PATHS = {
    "A": ("E1", "E2", "E3", "E4", "W5", "W6", "W7", "W8"),
    "B": ("W1", "W2", "W3", "W4", "E5", "E6", "E7", "E8"),
}
PATH_INDEX = np.array([[PANEL_INDEX[p] for p in names] for names in SERIES_PATHS.values()])
SALT_INLET_C = 290.
SALT_OUTLET_DESIGN_C = 565.
DESIGN_TOTAL_FLOW_KG_S = 853.6
DESIGN_THERMAL_POWER_W = 356e6
SALT_CP_J_KG_K = DESIGN_THERMAL_POWER_W / (DESIGN_TOTAL_FLOW_KG_S * (SALT_OUTLET_DESIGN_C - SALT_INLET_C))
RATED_FLOW = DESIGN_TOTAL_FLOW_KG_S / 2
AFD_MARGIN = .05
N_RINGS = 6
N_GROUPS = 16 * N_RINGS
# Separate from the AFD margin. Allows for integral mirror selection and sampling.
GRID_RESERVE = .012
THERMAL_SAMPLE_S = .25
THERMAL_RESERVE_C = .05
FACTORIAL = np.array([math.factorial(i) for i in range(8)], dtype=float)


def local_grid(case, panel, n_az=24, n_height=16):
    """A screen and its two neighbours including the W1/E1 seam."""
    rec = case.receiver
    width = 360 / rec.n_panels
    step = 3 * width / n_az
    az = (rec.panel_start_azimuth_deg + (panel - 1) * width + (np.arange(n_az) + .5) * step) % 360
    z = rec.bottom + (np.arange(n_height) + .5) * rec.height / n_height
    a, h = np.meshgrid(az, z)
    a, h = a.ravel(), h.ravel()
    return ReceiverGrid(az, z, surface_point(rec, a, h), surface_normal(a),
                        rec.radius * np.radians(step) * rec.height / n_height,
                        panel_of(rec, a), incident_limit_w_m2(rec, a, h), absorptivity_at(rec, a))


def max_afd_ratio(flux, grid):
    return float(np.max(np.asarray(flux).ravel() / grid.limit))


def afd_feasible(ratio, margin=AFD_MARGIN):
    return bool(ratio <= 1 - margin + 1e-9)


def panel_heat(flux, grid):
    """Integrate the actual impinging spots, including spill across sector boundaries."""
    return np.bincount(grid.panel, weights=np.asarray(flux).ravel() * grid.alpha,
                       minlength=16) * grid.cell_area / 1e6


def salt_temperatures(heat_mw, flows, previous=None, dt_s=0., inventory_kg=0.):
    """Exact constant-input response of 2 × 8 coupled mixed salt inventories.

    previous contains the previous outlets ordered by train, not compass.
    A zero inventory or omitted previous state requests the steady limit.
    """
    m = np.broadcast_to(np.asarray(flows, dtype=float), (2,))
    if np.any(m <= 0) or not np.all(np.isfinite(m)):
        raise ValueError("两条盐路流量均须为有限正数")
    heat_mw = np.asarray(heat_mw, dtype=float)
    if heat_mw.shape != (16,) or not np.isfinite(heat_mw).all() or np.any(heat_mw < 0):
        raise ValueError("须给出 16 屏各自的非负吸收功率")
    if not math.isfinite(inventory_kg) or inventory_kg < 0:
        raise ValueError("盐库存须为有限非负数")
    q = heat_mw[PATH_INDEX] * 1e6 / SALT_CP_J_KG_K
    if previous is None or inventory_kg == 0:
        return SALT_INLET_C + np.cumsum(q / m[:, None], axis=1)
    previous = np.asarray(previous, dtype=float)
    if not math.isfinite(dt_s) or dt_s <= 0 or previous.shape != (2, 8) or not np.isfinite(previous).all():
        raise ValueError("暂态盐路要求正时步及上一帧两条支路各八个出口温度")
    steady = SALT_INLET_C + np.cumsum(q / m[:, None], axis=1)
    # exp(x*(shift-I)) is a lower triangular convolution; shift**8 = 0.
    x = (m * dt_s / inventory_kg)[:, None]
    kernel = np.exp(-x) * x**np.arange(8) / FACTORIAL
    return steady + np.array([np.convolve(k, v)[:8] for k, v in zip(kernel, previous-steady)])


def outlet_peaks(heat_mw, flows, previous, dt_s, inventory_kg):
    """Maxima inside the hold interval, including stationary points between LP samples."""
    steady = salt_temperatures(heat_mw, flows)
    if previous is None or inventory_kg == 0:
        return steady[:, -1], np.zeros(2)
    flow = np.broadcast_to(flows, (2,))
    best, time = np.empty(2), np.empty(2)
    for j in range(2):
        coefs = (previous[j]-steady[j])[::-1] / FACTORIAL
        # T8(x) = steady8 + exp(-x) P(x), so stationary points solve P' - P = 0.
        derivative = np.r_[np.arange(1, 8) * coefs[1:], 0.] - coefs
        roots = np.polynomial.polynomial.polyroots(derivative)
        end = flow[j]*dt_s/inventory_kg
        x = np.array([0., end, *(z.real for z in roots if abs(z.imag) < 1e-8 and 0 < z.real < end)])
        y = steady[j, -1] + np.exp(-x) * np.polynomial.polynomial.polyval(x, coefs)
        idx = int(np.argmax(y))
        best[j], time[j] = y[idx], x[idx]*inventory_kg/flow[j]
    return best, time


def series_thermal_state(flux, grid, flows=RATED_FLOW, previous=None, dt_s=0., inventory_kg=0.):
    heat = panel_heat(flux, grid)
    m = np.broadcast_to(flows, (2,))
    out = salt_temperatures(heat, m, previous, dt_s, inventory_kg)
    rows, outlet, heat_by_path, required = [], {}, {}, {}
    for j, (name, route) in enumerate(SERIES_PATHS.items()):
        tin = SALT_INLET_C
        for k, label in enumerate(route):
            tout = float(out[j, k])
            rows.append(dict(branch=name, order=k + 1, panel=label,
                             heat_mw=float(heat[PANEL_INDEX[label]]), salt_inlet_c=tin,
                             salt_outlet_c=tout, mass_flow_kg_s=float(m[j])))
            tin = tout
        outlet[name] = tin
        heat_by_path[name] = float(heat[PATH_INDEX[j]].sum())
        required[name] = heat_by_path[name] * 1e6 / (SALT_CP_J_KG_K * (SALT_OUTLET_DESIGN_C - SALT_INLET_C))
    return dict(panel_rows=rows, branch_outlet_c=outlet, branch_heat_mw=heat_by_path,
                branch_required_flow_kg_s=required, branch_outlet_difference_c=abs(outlet["A"] - outlet["B"]),
                required_total_flow_kg_s=sum(required.values()), design_total_flow_kg_s=DESIGN_TOTAL_FLOW_KG_S,
                cp_j_kg_k=SALT_CP_J_KG_K)


def joint_operating_status(flux, grid, flows=RATED_FLOW, margin=AFD_MARGIN):
    ratio = max_afd_ratio(flux, grid)
    thermal = series_thermal_state(flux, grid, flows)
    hottest = max(thermal["branch_outlet_c"].values())
    return dict(afd_ratio=ratio, hottest_outlet_c=hottest,
                afd_feasible=afd_feasible(ratio, margin),
                thermal_feasible=hottest <= SALT_OUTLET_DESIGN_C + 1e-6,
                violation=max(ratio / (1 - margin), hottest / SALT_OUTLET_DESIGN_C),
                thermal=thermal)


def sector_centres(rec):
    return (rec.panel_start_azimuth_deg + (np.arange(16) + .5) * 22.5) % 360


def make_aims(case, sectors, targets):
    """Expand 16 absolute (azimuth, z) pairs, without adding any aiming spread."""
    targets = np.asarray(targets, dtype=float)
    if targets.shape != (16, 2) or not np.isfinite(targets).all():
        raise ValueError("请为每个扇区提供一个有限的方位角与高度")
    az, z = targets.T
    rec = case.receiver
    if (np.any(panel_of(rec, az) != np.arange(16)) or
            np.any((z < rec.bottom) | (z > rec.top))):
        raise ValueError("瞄准点必须位于本扇区对应管屏的受热面内")
    return az[sectors], z[sectors]


@njit(cache=True, nogil=True)
def _accumulate(points, normals, heights, aims, directions, sigmas, powers, groups, ng):
    # HFLCAL as in optics.footprints_at. At a fixed azimuth u is constant
    # and v advances linearly in z. Evaluate the exponential by recurrence.
    na, nz = len(points), len(heights)
    result = np.zeros((ng, na, nz))
    dz = heights[1] - heights[0]
    for i in range(len(groups)):
        if powers[i] <= 0:
            continue
        g = groups[i]
        tx, ty, tz = directions[i]
        rho = math.sqrt(tx * tx + ty * ty)
        hx, hy = tx / rho, ty / rho
        inv = .5 / sigmas[i] ** 2
        scale = powers[i] * inv / math.pi
        dv = rho * dz
        factor = math.exp(-2 * inv * dv * dv)
        for j in range(na):
            cos_s = -(tx * normals[j, 0] + ty * normals[j, 1])
            if cos_s <= 0:
                continue
            dx = points[j, 0] - aims[i, 0]
            dy = points[j, 1] - aims[i, 1]
            u = hy * dx - hx * dy
            if u * u * inv > 40:
                continue
            v = rho * (heights[0] - aims[i, 2]) - tz * (dx * hx + dy * hy)
            val = scale * cos_s * math.exp(-inv * (u * u + v * v))
            ratio = math.exp(-inv * dv * (2 * v + dv))
            for k in range(nz):
                result[g, j, k] += val
                val *= ratio
                ratio *= factor
    return result


@dataclass
class Beams:
    aim: np.ndarray
    t: np.ndarray
    sigma: np.ndarray
    power: np.ndarray
    visibility: Visibility | None = None
    solar: np.ndarray | None = None
    unobstructed: np.ndarray | None = None

    def joint(self, case, xyz, on, config):
        if len(xyz) != len(self.t) or self.solar is None or self.unobstructed is None:
            raise ValueError("完整镜场及原始光束缺失，不能做联合遮挡复核")
        normal = self.solar+self.t
        normal /= np.maximum(1.e-12,np.linalg.norm(normal, axis=1, keepdims=True))
        vis = visibility(xyz, normal, self.solar, self.t, case.heliostat, case.receiver,
                         on=on, review=config)
        return Beams(self.aim, self.t, self.sigma, self.unobstructed*vis.combined,
                     vis, self.solar, self.unobstructed)

    def grouped(self, grid, groups, ng):
        n = grid.shape[1]
        return _accumulate(grid.points[:n], grid.normals[:n], grid.z, self.aim, self.t,
                           self.sigma, self.power, groups, ng).transpose(0, 2, 1).reshape(ng, -1)

    def at(self, grid, cells):
        return optics.footprints_at(grid.points[cells], grid.normals[cells],
                                    self.aim, self.t, self.sigma, self.power)


def beams_at(case, xyz, az, z, sun_vec, dni, *, review=None, on=None):
    aim = surface_point(case.receiver, az, z)
    _, t, distance, cosine = optics.heliostat_geometry(xyz, aim, sun_vec)
    hel = case.heliostat
    sigma = optics.beam_sigma(distance, cosine, hel, case.sun)
    power = dni * hel.area * hel.reflectivity * hel.cleanliness * cosine * optics.attenuation(
        distance, case.atmosphere)
    plain = Beams(aim, t, sigma, power, solar=np.asarray(sun_vec), unobstructed=power)
    if review is None and case.shading.enabled:
        if on is None:
            raise ValueError("启用遮挡须显式给出全镜场在投掩码或使用联合复核配置")
        review = Review(samples=case.shading.n_points, tower=case.shading.tower_shadow)
    return plain if review is None else plain.joint(case,xyz,on,review)


def branch_caps(flows):
    return np.broadcast_to(flows, (2,)) * SALT_CP_J_KG_K * (SALT_OUTLET_DESIGN_C - SALT_INLET_C) / 1e6


@dataclass
class Plan:
    fraction: np.ndarray
    power: float
    heat: np.ndarray


def transient_budget(flows, previous, dt_s, inventory_kg):
    """Linear outlet bounds every 0.25 s, ordered [sample, branch, path position]."""
    if previous is None or inventory_kg == 0:
        return None
    if dt_s <= 0 or inventory_kg < 0:
        raise ValueError("热工采样要求正时步和盐库存")
    times = np.linspace(0, dt_s, math.ceil(dt_s/THERMAL_SAMPLE_S)+1)[1:]
    rates = np.broadcast_to(flows, (2,))[None, :, None]
    x = times[:, None, None] * rates / inventory_kg
    order = np.arange(7, -1, -1)
    weights = np.exp(-x) * x**order / FACTORIAL[::-1]
    offset = SALT_INLET_C + (weights*(previous-SALT_INLET_C)).sum(axis=2)
    # A heat input at screen j traverses 8-j first order mixing stages.
    gains = 1e6/SALT_CP_J_KG_K/rates * gammainc(order+1, x)
    limits = SALT_OUTLET_DESIGN_C - offset
    if np.any(limits <= 0):
        raise RuntimeError("上一周期存热已使下步出口设计校核不可行")
    limits -= np.minimum(THERMAL_RESERVE_C, .5*limits)
    return gains / limits[:, :, None]


def optimize_load(maps, grid, flows=RATED_FLOW, margin=AFD_MARGIN, reserve=GRID_RESERVE,
                  transient=None):
    """Maximise absorbed MW by choosing an active fraction per radial group.

    AFD limits are pointwise. Branch heat inequalities account for the portions
    of *every* sector's spot that spill onto screens of the other train.
    """
    alpha_area = grid.alpha * grid.cell_area / 1e6
    if np.array_equal(grid.panel[:grid.shape[1]], np.repeat(np.arange(16), grid.shape[1] // 16)):
        heat = ((maps * alpha_area).reshape(len(maps), grid.shape[0], 16, -1)
                .sum(axis=(1, 3)))
    else:
        heat = np.array([panel_heat(row, grid) for row in maps])
    branch = heat[:, PATH_INDEX].sum(axis=2)
    cap = branch_caps(flows)
    limit = grid.limit * (1 - margin - reserve)
    if (margin < 0 or reserve < 0 or not np.isfinite(limit).all() or not np.isfinite(cap).all()
            or np.any(limit <= 0) or np.any(cap <= 0)):
        raise ValueError("AFD、流量或裕度设置无效")
    binding = maps.sum(axis=0) > limit
    a = np.vstack((maps[:, binding].T / limit[binding, None], branch.T / cap[:, None]))
    power = heat.sum(axis=1)
    if transient is not None:
        thermal = np.einsum("gbi,tbi->tbg", heat[:, PATH_INDEX], transient).reshape(-1, len(maps))
        a = np.vstack((a, thermal[thermal.sum(axis=1) > 1.]))
    if (a.sum(axis=1) <= 1).all():
        x = np.ones(len(maps))
    else:
        # No lower bound on energy. With positive caps, off is always feasible.
        lp = linprog(-power, A_ub=a, b_ub=np.ones(len(a)), bounds=(0, 1), method="highs")
        if not lp.success:
            raise RuntimeError(lp.message)
        x = np.clip(lp.x, 0, 1)
    return Plan(x, float(x @ power), x @ heat)


class FieldModel:
    def __init__(self, case, field, resolution=(128, 32), *, review=None):
        if case.receiver.n_panels != 16 or case.heliostat.tracking_error_mrad != 0:
            raise ValueError("哈密理想瞄准模型要求 16 屏、零跟踪误差")
        if case.shading.enabled and review is None:
            raise ValueError("分扇区响应叠加要求关闭镜间阴影与遮挡，或显式使用联合复核配置")
        self.review = review
        if resolution[0] < 16 or resolution[1] < 2:
            raise ValueError("全周计算至少要有 16 列、2 行表面网格")
        self.case, self.field = case, field
        self.rec = rec = case.receiver
        self.grid = build_grid(rec, *resolution)
        self.sector = panel_of(rec, heliostat_azimuth(rec, field.xyz))
        self.middle = np.column_stack([sector_centres(rec), np.full(16, rec.center[2])])
        radii = np.linalg.norm(field.xyz[:, :2] - rec.center[:2], axis=1)
        self.group = np.zeros(field.n, dtype=np.int64)
        self.indices = []
        self.ranks = np.zeros(field.n, dtype=np.int64)
        self.sizes = np.zeros(N_GROUPS, dtype=np.int64)
        # A repeatable, spatially mixed priority within each annulus. No noise
        # is added to the pointing direction. Reuse the same order at all times.
        priority = (field.ids.astype(np.uint64) * 2654435761) % (2**32)
        for s in range(16):
            idx = np.flatnonzero(self.sector == s)
            if len(idx) < N_RINGS:
                raise ValueError(f"{PANEL_NAMES[s]} 镜数不足")
            self.indices.append(idx)
            for j, members in enumerate(np.array_split(idx[np.argsort(radii[idx])], N_RINGS)):
                g = s * N_RINGS + j
                self.group[members] = g
                self.sizes[g] = len(members)
                self.ranks[members[np.argsort(priority[members])]] = np.arange(len(members))

    def response(self, targets, vector, dni):
        if not np.isfinite(dni).all() or np.any(np.asarray(dni) < 0):
            raise ValueError("DNI 必须为有限非负数")
        az, z = make_aims(self.case, self.sector, targets)
        b = beams_at(self.case, self.field.xyz, az, z, vector, dni, review=self.review)
        return b, b.grouped(self.grid, self.group, N_GROUPS)

    def operate(self, b, maps, flows=RATED_FLOW, plan=None, transient=None):
        """Round to a discrete mirror mask, then verify and trim real spot excess."""
        margin = self.case.aps.safety_margin
        grid = self.grid
        if plan is None:
            plan = optimize_load(maps, grid, flows, margin, transient=transient)
        counts = np.floor(plan.fraction * self.sizes + 1e-7).astype(int)
        active = self.ranks < counts[self.group]
        mask_groups = np.zeros(len(active), dtype=np.int64)
        for iteration in range(18):
            if self.review is not None:
                b = b.joint(self.case,self.field.xyz,active,self.review)
            real = Beams(b.aim, b.t, b.sigma, b.power * active)
            flux = real.grouped(grid, mask_groups, 1)[0]
            heat = panel_heat(flux, grid)
            ratios = heat[PATH_INDEX].sum(axis=1) / branch_caps(flows)
            if transient is not None:
                ratios = np.r_[ratios, (heat[PATH_INDEX] * transient).sum(axis=2).ravel()]
            excess = flux - grid.limit * (1 - margin - GRID_RESERVE)
            if excess.max() <= 1e-5 and ratios.max() <= 1 + 1e-10:
                return flux, active
            if iteration == 17:
                raise RuntimeError("整镜复核未收敛，未输出越限方案")
            # Trim the largest contributors at one local maximum per panel.
            if excess.max() > 1e-5:
                cells = np.array([m[np.argmax(excess[m])] for p in range(16)
                                  if (m := np.flatnonzero((grid.panel == p) & (excess > 1e-5))).size])
                contributions = real.at(grid, cells)
                for k, cell in enumerate(cells):
                    col = contributions[:, k]
                    left = excess[cell] - col[~active].sum()
                    if left <= 0:
                        continue
                    rank = np.argsort(-col * active)
                    n = np.searchsorted(np.cumsum(col[rank]), left) + 1
                    active[rank[:n]] = False
            else:
                # Trim in order of estimated branch contribution and recompute.
                j = int(np.argmax(ratios))
                p = PATH_INDEX[j % 2]
                cells = np.isin(grid.panel, p)
                q = (maps[:, cells] * grid.alpha[cells]).sum(axis=1)
                overshoot = (ratios.max() - 1) * branch_caps(flows)[j % 2]
                gain = q * grid.cell_area / (1e6 * self.sizes)
                if j >= 2:
                    weights = np.zeros(16)
                    weights[p] = transient[(j-2)//2, j%2]
                    gain = (maps @ (weights[grid.panel] * grid.alpha) *
                            grid.cell_area / (1e6 * self.sizes))
                    overshoot = ratios.max() - 1
                weighted = gain[self.group]
                order = np.flatnonzero(active & (b.power > 0) & (weighted > 0))
                order = order[np.argsort(-weighted[order], kind="stable")]
                if not len(order):
                    raise RuntimeError("支路热量超限且无可撤镜，未输出越限方案")
                stop = np.searchsorted(np.cumsum(gain[self.group[order]]), overshoot * 1.05) + 1
                active[order[:stop]] = False
