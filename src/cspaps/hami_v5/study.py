"""Reproducible Hami-only optical/thermal comparisons, no access to live actuators.

The LP and the separate-choice upper bound both refer to a *frozen*
linear response. Any candidate proposed by that model is evaluated again
using actual joint poses, all panels, independent local probes and both trains.
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from ..hami import (
    PANEL_NAMES,
    PATH_INDEX,
    SALT_OUTLET_DESIGN_C,
    beams_at,
    branch_caps,
    salt_temperatures,
)
from ..hami_v3.afd import resolve
from ..hami_v3.assignment import selected, small_test, solve
from ..hami_v3.common import csv_out, heat, incident, key, masked, means, sha
from ..hami_v3.static import verify
from ..hami_v3.witness import contributions
from ..hami_v4.plans import Plan, beams, static_snapshot
from ..hami_v4.spec import clean, digest, normalize, write
from ..receiver import surface_normal, surface_point

PROTOCOL = "hami-comparison/1"
SOLVER_SECONDS = 4.0
BACKGROUNDS = ("off", "neighbors", "field")
PANELS = ("E1", "W1")
SCALES = (1.0, 1.005)  # nominal objective, research stress run with 0.5 % more direct irradiance
DATA_NOTE = "冻结光学响应的离散上界只对当轮名义系数成立。全场重算含联合遮挡，不是全局最优性证书。"


def target_heights(center, baseline, *, synthetic=False):
    z = np.sort(np.r_[center + np.array([-6.0, -2.0, 0.0, 2.0, 4.0, 6.0]), baseline])
    if len(np.unique(z)) != 7:
        if synthetic and baseline == center:
            return center + np.arange(-6.0, 7.0, 2.0)
        raise ValueError("B00 高度与候选重复，未擅自增补点位")
    return z


def background(s, panel, name):
    p = PANEL_NAMES.index(panel)
    if name not in BACKGROUNDS or panel not in PANELS:
        raise ValueError("未知研究屏或背景")
    keep = s.mask[0] & s.available & (s.sector != p)
    if name == "off":
        return np.zeros(s.n, bool)
    if name == "neighbors":
        return keep & np.isin(s.sector, [(p - 1) % 16, (p + 1) % 16])
    return keep


def candidate_sets(z, center, baseline):
    single = int(np.argmin(abs(z - baseline)))
    alt = int(np.argmax(abs(z - baseline)))
    return ((single,), tuple(sorted((single, alt))), tuple(range(len(z))))


@dataclass
class Library:
    ix: np.ndarray
    heights: np.ndarray
    azimuth: float
    maps: np.ndarray
    paths: np.ndarray
    power: np.ndarray
    visible: np.ndarray
    coefficient: np.ndarray


def library(s, panel, reference, folder):
    p = PANEL_NAMES.index(panel)
    ix = np.flatnonzero((s.sector == p) & s.available)
    if not len(ix):
        raise ValueError("本扇区没有可用镜")
    g = s.grids[0]
    rec = s.model.rec
    az, base = s.pose[p]
    z = target_heights(rec.center[2], base, synthetic=bool(os.getenv("HAMI_V5_SYNTHETIC")))
    if z[0] < rec.bottom or z[-1] > rec.top or int((az % 360) // 22.5) != p:
        raise ValueError("基准或候选越过屏界")
    xyz = s.model.field.xyz[ix]
    angle = np.full(len(ix), az)
    wall = surface_normal(angle)
    maps = np.empty((len(ix), len(z), len(g.panel)))
    paths = np.empty((len(ix), len(z), 2))
    coefficient = reference.visibility.combined[ix].copy()
    valid = np.zeros((len(ix), len(z)), bool)
    for k, h in enumerate(z):
        b = beams_at(s.model.case, xyz, angle, np.full(len(ix), h), s.vector, s.dni)
        ok = ((b.t * wall).sum(axis=1) < 0) & (b.power > 0)
        valid[:, k] = ok
        # Store unshadowed responses. Retain zero-visibility rows so a new
        # joint pose can illuminate them without dividing by a zero factor.
        b = masked(b, ok)
        q = b.grouped(g, np.arange(len(ix)), len(ix)) / 1000.0
        maps[:, k, :] = q
        panels = (q * g.alpha).reshape(len(ix), g.shape[0], 16, -1).sum(axis=(1, 3)) * g.cell_area / 1000
        paths[:, k, :] = panels[:, PATH_INDEX].sum(axis=2)
    if not valid.any(axis=0).all():
        raise ValueError("候选存在整档不可见")
    radial = np.degrees(np.arctan2(xyz[:, 0], xyz[:, 1])) % 360.0
    csv_out(
        folder / (panel + "-candidates.csv"),
        dict(
            id=np.repeat(s.model.field.ids[ix], 7),
            kks=np.repeat(s.kks[ix], 7),
            k=np.tile(np.arange(7), len(ix)),
            height_m=np.tile(z, len(ix)),
            b00_az_deg=np.repeat(angle, 7),
            screen_mid_deg=(p + 0.5) * 22.5,
            radial_deg=np.repeat(radial, 7),
            visible=valid.ravel(),
            frozen_absorbed_MW=(paths.sum(axis=2) * coefficient[:, None]).ravel(),
        ),
    )
    return Library(ix, z, float(az), maps, paths, paths.sum(axis=2), valid, coefficient)


def independent(power):
    best = power.argmax(axis=1)
    return np.where(power.max(axis=1) > 0, best, -1)


def decision(lib, allowed, cap, branch=None, *, coefficient=None, seconds=SOLVER_SECONDS):
    """Reduce only rows whose maximum over every discrete choice cannot bind."""
    ix = np.array(allowed, int)
    weight = lib.coefficient if coefficient is None else coefficient
    if weight.shape != (len(lib.ix),) or not np.isfinite(weight).all() or np.any((weight < 0) | (weight > 1)):
        raise ValueError("冻结可见比例无效")
    power = lib.power[:, ix] * weight[:, None]
    if (cap < 0).any() or (branch is not None and (branch < 0).any()):
        return None
    maximum = np.zeros((len(power), len(cap)))
    for k in ix:
        np.maximum(maximum, lib.maps[:, k, :], out=maximum)
    keep = (maximum * weight[:, None]).sum(axis=0) >= cap - 1.0e-9
    del maximum
    cells = np.flatnonzero(keep)
    mat = lib.maps[:, ix[:, None], cells]
    fc = [mat * weight[:, None, None]]
    upper = [cap[cells]]
    if branch is not None:
        fc.append(lib.paths[:, ix, :] * weight[:, None, None])
        upper.append(branch)
    result = solve(
        np.ascontiguousarray(np.concatenate(fc, axis=2)),
        power,
        np.concatenate(upper),
        seconds=seconds,
        max_rounds=24,
    )
    result.choice = np.where(result.choice >= 0, ix[result.choice], -1)
    return result


def materialize(s, lib, base, choice):
    pose = s.pose[s.sector].copy()
    active = base.copy()
    if (
        choice.shape != (len(lib.ix),)
        or np.any((choice < -1) | (choice >= len(lib.heights)))
        or not np.issubdtype(choice.dtype, np.integer)
        or len(np.unique(lib.ix)) != len(lib.ix)
    ):
        raise ValueError("每个可调镜号须对应唯一的撤出或高度选项")
    if (base & ~s.available).any() or not s.available[lib.ix].all():
        raise ValueError("镜单包含不可用镜")
    use = choice >= 0
    ix = lib.ix[use]
    if base[lib.ix].any() or not lib.visible[use, choice[use]].all():
        raise ValueError("背景重复或候选不可见")
    active[ix] = True
    pose[ix, 1] = lib.heights[choice[use]]
    return pose, active


def context(s, pose, on, flow):
    b = beams(s, pose, on=on)
    q = incident(b, s.grids[0], on)
    absorbed = heat(q, s.grids[0])
    return b, q, absorbed, salt_temperatures(absorbed, flow)


def matrix(s, b, on):
    g = s.grids[0]
    field = masked(b, on).grouped(g, s.sector, 16) * g.alpha
    return field.reshape(16, g.shape[0], 16, -1).sum(axis=(1, 3)) * g.cell_area / 1.0e6


def review(s, sc, flow, pose, on, initial, mode, *, scales=SCALES):
    """Only B updates the temperature in the capacity law. A also reports the resulting outlets."""
    tic = time.perf_counter()
    b, q, load, updated = context(s, pose, on, flow)
    matrix_mw = matrix(s, b, on)
    if abs(matrix_mw.sum() - load.sum()) > 1.0e-7:
        raise ArithmeticError("跨屏矩阵不守恒")
    instances = []
    for f in scales:
        state = salt_temperatures(load * f, flow)
        temp = state if mode == "B" else initial
        actual = masked(b, f)
        try:
            rows, fields = verify(s, sc, actual, on, temp, flow)
        except ValueError as exc:
            if "热状态超出" not in str(exc):
                raise
            instances.append(
                dict(
                    factor=f,
                    valid=False,
                    passed=False,
                    reason=str(exc),
                    outlets=state[:, -1].tolist(),
                    margin=None,
                )
            )
            continue
        worst = min(rows, key=lambda r: r["left"])
        point = dict(
            panel=worst["left_panel"],
            z=worst["left_z_m"],
            az=worst["left_az_deg"],
            space=worst["left_space"],
            grid=worst["grid"],
        )
        spot = Surface(s, point)
        values = contributions(masked(actual, on), spot, 0)
        owners = np.argsort(-values, kind="stable")[:12]
        total = float(values.sum())
        sources = [
            dict(id=str(s.model.field.ids[i]), sector=PANEL_NAMES[s.sector[i]], fd=float(values[i]))
            for i in owners
            if values[i] > 0
        ]
        point.update(
            fd=total,
            afd=(total + worst["left"]) / sc.check,
            contributors=sources,
            other=total - sum(r["fd"] for r in sources),
        )
        local = all(row["check_pass"] for row in rows)
        thermal = bool(
            (state[:, -1] <= SALT_OUTLET_DESIGN_C).all()
            and (load[PATH_INDEX].sum(axis=1) * f <= branch_caps(flow)).all()
        )
        instances.append(
            dict(
                factor=f,
                valid=True,
                passed=local and (mode != "B" or thermal),
                optical=local,
                thermal=thermal,
                outlets=state[:, -1],
                margin=worst["left"],
                spot=point,
                branchMarginMW=branch_caps(flow) - load[PATH_INDEX].sum(axis=1) * f,
                outletMarginC=SALT_OUTLET_DESIGN_C - state[:, -1],
                workMargin=min(v["work_left"] for v in rows),
                constraints=[name for name, ok in (("局部 AFD", local), ("分路容量与出口", thermal)) if not ok],
                raw=min(v["raw_left"] for v in rows),
                maxUtil=max(v["afd_ratio"] for v in rows),
                meshPowerMW=[row["power_mw"] for row in rows],
                meshMargins=[row["left"] for row in rows],
                witnessCount=worst["witness"]["points"],
                duration=time.perf_counter() - tic,
            )
        )
    valid = all(item["valid"] for item in instances)
    worst = min(instances, key=lambda row: row["margin"] if row["valid"] else -np.inf)
    powermw = float(load.sum())
    result = dict(
        absorbedMW=powermw,
        incidentMW=float(q.sum() * s.grids[0].cell_area / 1000),
        spillMW=float(b.power[on].sum() / 1.0e6 - q.sum() * s.grids[0].cell_area / 1000),
        online=int(on.sum()),
        opticalVersion=b.visibility.config.version,
        reviewSeconds=time.perf_counter() - tic,
        valid=valid,
        passed=all(item["passed"] for item in instances),
        checks=instances,
        outletsC=updated[:, -1],
        limiting=worst.get("spot"),
        margin=worst["margin"],
        maxUtil=max((x.get("maxUtil", 0) for x in instances), default=None) if valid else None,
        matrixMW=matrix_mw,
        plan=key(pose, on),
    )
    if not valid:
        result.update(reason="至少一个复核场景超出温流有效域")
    elif not result["passed"]:
        result["reason"] = "、".join(sorted({name for v in instances for name in v["constraints"]}))
    result["overWorkLine"] = any(v.get("workMargin", 0) < 0 for v in instances)
    return result, updated


class Surface:
    def __init__(self, s, point):
        a, z = np.array([point["az"]]), np.array([point["z"]])
        self.points = surface_point(s.model.rec, a, z)
        self.normals = surface_normal(a)


def save_plan(s, root, label, pose, on, choice=None):
    target = root / (label + ".npz")
    np.savez_compressed(
        target,
        ids=s.model.field.ids,
        kks=s.kks,
        xyz=s.model.field.xyz,
        sector=s.sector,
        available=s.available,
        pose=pose,
        on=on,
        choice=choice if choice is not None else np.empty(0, int),
    )
    return dict(file=target.name, sha256=sha(target))


def frozen_report(s, lib, base, sc, flow, reference, initial, allowed, mode):
    g = s.grids[0]
    q0 = incident(reference, g, base)
    bg_load = heat(q0, g)
    temp = initial.copy()
    if mode not in ("0", "A", "B"):
        raise ValueError("未知离线模型")
    coefficient = lib.coefficient.copy()
    frozen = lib.power * lib.coefficient[:, None]
    initial_bg = float(bg_load.sum())
    choices = independent(frozen[:, allowed])
    choices = np.where(choices >= 0, np.array(allowed)[choices], -1)
    bound = float(initial_bg + frozen[:, allowed].max(axis=1).sum())
    iterations = []
    tic = time.perf_counter()
    estimate = bound
    status = "unconstrained"
    max_iter = int(sc.cfg["thermal"]["iterations"]) if mode == "B" else 1
    solved = None
    budget_hit = False
    upper = bound
    for k in range(max_iter):
        if mode != "0":
            try:
                limit = sc.grid(g, s.model.rec, means(temp), flow)
            except ValueError:
                return None, "热状态出域，当前镜单不能评估"
            residual = limit * sc.work / max(SCALES) - q0
            caps = branch_caps(flow) / max(SCALES) - bg_load[PATH_INDEX].sum(axis=1) if mode == "B" else None
            solved = decision(lib, allowed, residual, caps, coefficient=coefficient)
            if solved is None:
                return None, (
                    "背景负荷在本轮已超过求解线或分路容量，扩大至全场协调"
                    if k == 0
                    else "更新邻镜可见率后背景超出容量，应改全场协调"
                )
            choices = solved.choice
            estimate = solved.power + float(bg_load.sum())
            status = solved.status
            budget_hit |= "timeout" in status
            upper = float(bg_load.sum() + solved.bound)
        pose, on = materialize(s, lib, base, choices)
        if mode != "B":
            break
        be, _, absorbed, state = context(s, pose, on, flow)
        # Replay the selected *joint* scene. Freeze its per-active-mirror
        # visibility at the next solve, including any changes on fixed mirrors.
        # A parked mirror has no measured outgoing response. Its next candidate
        # uses the shared all-on reference, never the horizontal park factor.
        next_coeff = np.where(on[lib.ix], be.visibility.combined[lib.ix], lib.coefficient)
        next_bg = incident(be, g, base)
        response_change = float(np.max(np.abs(next_coeff - coefficient)))
        bg_change = float(np.max(np.abs(next_bg - q0)))
        dt = float(abs(temp - state).max())
        try:
            dl = float(abs(sc.grid(g, s.model.rec, means(state), flow) - limit).max())
        except ValueError:
            return None, "新姿态热状态超出限值有效域"
        iterations.append(
            dict(
                temperatureC=dt,
                limitKw=dl,
                plan=key(pose, on),
                visibilityDelta=response_change,
                backgroundDeltaKw=bg_change,
                solveSeconds=solved.elapsed,
                rounds=solved.rounds,
                solver=solved.status,
                nominalMW=estimate,
                linearUpperMW=upper,
                correctedMW=float(absorbed.sum()),
                coefficientKey=key(coefficient, q0),
                changes=int(np.sum(coefficient != next_coeff)),
            )
        )
        temp = state
        coefficient = next_coeff
        q0 = next_bg
        bg_load = heat(q0, g)
        tolerances = sc.cfg["thermal"]
        converged = (
            dt <= tolerances["tol_temperature_c"]
            and dl <= tolerances["tol_limit_kw"]
            and bg_change <= tolerances["tol_limit_kw"]
            and response_change == 0
        )
        if converged or budget_hit:
            break
    elapsed = time.perf_counter() - tic
    result, updated = review(s, sc, flow, pose, on, initial, mode)
    if mode == "B" and not converged:
        result.update(passed=False, reason="联合遮挡与热状态迭代未收敛")
    active = choices >= 0
    commonMW = float(initial_bg + frozen[active, choices[active]].sum())
    if commonMW > bound + 1.0e-8 or upper < estimate - 1.0e-8:
        raise ArithmeticError("同一冻结响应下的上界小于方案值")
    result.update(
        mode=mode,
        heights=list(map(float, lib.heights[list(allowed)])),
        count=len(allowed),
        sectorOnline=int((choices >= 0).sum()),
        backgroundOnline=int(base.sum()),
        frozenUpperMW=bound,
        linearUpperMW=upper,
        linearMW=estimate,
        linearGapMW=max(0.0, upper - estimate),
        jointDeltaMW=result["absorbedMW"] - estimate,
        solveSeconds=elapsed,
        solver=status,
        iterations=iterations,
        timedOut=budget_hit,
        knownFeasible=bool(result["passed"]),
        frozenMW=commonMW,
        frozenGapMW=bound - commonMW,
        frozenBackgroundMW=initial_bg,
        decisions=int(len(lib.ix)),
        candidates=int(lib.visible[:, allowed].sum()),
        solverSecondsPerRound=SOLVER_SECONDS,
        solverRounds=solved.rounds if solved is not None else 0,
        frozenModel=key(lib.coefficient, np.array(allowed), base),
        feedback="B 按在投镜联合可见比例及背景响应重解，撤镜候选使用全投参考"
        if mode == "B"
        else "全投参考系数",
    )
    if result["timedOut"]:
        result.update(passed=False, reason="求解预算耗尽，仅保留复核记录")
    return (result, pose, on, choices), ""


def compare_local(s, sc, flow, initial, reference, root, panel, progress):
    lib = library(s, panel, reference, root)
    p = PANEL_NAMES.index(panel)
    rec = s.model.rec
    groups = candidate_sets(lib.heights, rec.center[2], s.pose[p, 1])
    rows = []
    details = {}
    project = []
    best = None
    for name in BACKGROUNDS:
        base = background(s, panel, name)
        bg, _, _, _ = context(s, s.pose[s.sector], base, flow)
        checks, _ = verify(s, sc, bg, base, initial, flow)
        tight = min(checks, key=lambda item: item["left"])
        details[name] = dict(
            online=int(base.sum()),
            plan=key(base, s.pose),
            margin=tight["left"],
            tightPanel=tight["left_panel"],
            work=tight["work_left"],
            passed=tight["check_pass"],
            action="扩大可调范围到全场" if not tight["check_pass"] else "固定背景",
        )
        for allowed in groups:
            for mode in ("0", "A", "B"):
                label = f"{panel}-{name}-{len(allowed)}-{mode}"
                progress("离线复核 " + label)
                output, reason = frozen_report(s, lib, base, sc, flow, reference, initial, allowed, mode)
                common = dict(
                    id=label,
                    panel=panel,
                    background=name,
                    mode=mode,
                    count=len(allowed),
                    candidateKey=key(lib.ix, lib.heights, np.array(allowed)),
                    backgroundId=details[name]["plan"],
                )
                if output is None:
                    rows.append(dict(**common, passed=False, reason=reason))
                    continue
                result, pose, on, choices = output
                if not np.array_equal(on[s.sector != p], base[s.sector != p]):
                    raise ArithmeticError("覆盖了固定背景")
                record = save_plan(s, root, label, pose, on, choices)
                rows.append({**common, **result, **record})
                if (
                    name == "field"
                    and mode == "B"
                    and result["passed"]
                    and (best is None or result["absorbedMW"] > best[0])
                ):
                    best = (result["absorbedMW"], label, pose, on)
    # A repeatable *hypothetical* table sweep; no default AFD is changed.
    levels = [1.60, 1.45, 1.30, 1.20, 1.15, 1.10, 1.05, 1.025, 1.0, 0.99, 0.98, 0.97, 0.90, 0.80, 0.65]
    for f in levels:
        base = background(s, panel, "field")
        h = dict(sc.cfg, source="custom", mean_kw=sc.level * f)
        sub = resolve(h)
        output, reason = frozen_report(s, lib, base, sub, flow, reference, initial, groups[-1], "A")
        item = dict(panel=panel, meanKw=h["mean_kw"], scenario=sub.id, upperContext="frozen", multiplier=f)
        if output is None:
            q = incident(reference, s.grids[0], base)
            residual = sub.grid(s.grids[0], rec, means(initial), flow) * sub.work / max(SCALES) - q
            spot = int(residual.argmin())
            item.update(
                passed=False,
                reason=reason,
                backgroundExceeded=bool(residual[spot] < 0),
                panelExceeded=PANEL_NAMES[s.grids[0].panel[spot]],
                workMargin=float(residual[spot]),
            )
        else:
            result, pose, on, choice = output
            best_free = independent(lib.power * lib.coefficient[:, None])
            item.update(
                passed=result["passed"],
                margin=result["margin"],
                backgroundExceeded=False,
                switchedFromUpper=int(np.sum((choice >= 0) & (choice != best_free))),
                moved=int(np.sum(on[lib.ix] & (pose[lib.ix, 1] != s.pose[p, 1]))),
                removed=int(np.sum(choice < 0)),
                powerMW=result["absorbedMW"],
                **save_plan(s, root, f"{panel}-scan-{f}", pose, on, choice),
            )
        project.append(item)
    transitions = dict(
        firstMove=next((v["meanKw"] for v in project if v["passed"] and v.get("switchedFromUpper")), None),
        firstCut=next((v["meanKw"] for v in project if v["passed"] and v.get("removed")), None),
        firstBackground=next((v["meanKw"] for v in project if v["backgroundExceeded"]), None),
    )
    meta = dict(
        scanThresholds=transitions,
        heights=lib.heights,
        angles=dict(b00=lib.azimuth, screen=(p + 0.5) * 22.5, radial="逐镜北起顺时针，见候选表"),
        valid=lib.visible.sum(axis=0),
        total=len(lib.ix),
        backgrounds=details,
        groups=[lib.heights[list(idx)].tolist() for idx in groups],
        scan=project,
    )
    return rows, meta, best


def quotas(demand, capacity):
    """Cell-wise proportional reservation with one pool. Empty cells remain unallocated."""
    if (
        not np.isfinite(demand).all()
        or (demand < 0).any()
        or not np.isfinite(capacity).all()
        or (capacity < 0).any()
    ):
        raise ValueError("不可用的配额输入")
    total = demand.sum(axis=0)
    share = np.divide(demand, total, where=total > 0, out=np.zeros_like(demand, dtype=float))
    amount = share * np.minimum(capacity, total)
    if (amount.sum(axis=0) > capacity + 1.0e-9).any():
        raise ArithmeticError("配额总和超过本地容量")
    return amount


def pool(s, sc, flow, initial, root, progress):
    """One shared B00 aim per sector for the three allocation policies, plus a centre reference."""
    from ..hami_v3.assignment import improve

    g = s.grids[0]
    rec = s.model.rec
    base = s.pose[s.sector].copy()
    limits = sc.grid(g, rec, means(initial), flow) * sc.work / max(SCALES)
    branch = branch_caps(flow) / max(SCALES)
    ref = beams(s, base, on=s.available)
    allq = incident(ref, g, s.available)
    # No row whose total at all-on is less than its capacity can bind in this frozen one-aim problem.
    keep = allq >= limits - 1.0e-8
    ix = np.flatnonzero(s.available)
    caps = np.r_[limits[keep], branch]
    a = np.empty((len(ix), 1, len(caps)))
    for k in range(0, len(ix), 384):
        from ..hami_v3.common import subset

        indices = ix[k : k + 384]
        cell = subset(ref, indices).grouped(g, np.arange(len(indices)), len(indices)) / 1000.0
        panel = (cell * g.alpha).reshape(len(indices), g.shape[0], 16, -1).sum(axis=(1, 3)) * g.cell_area / 1000
        a[k : k + len(indices), 0, :-2] = cell[:, keep]
        a[k : k + len(indices), 0, -2:] = panel[:, PATH_INDEX].sum(axis=2)
    power = a[:, :, -2:].sum(axis=2)
    frozen = np.r_[allq[keep], heat(allq, g)[PATH_INDEX].sum(axis=1)]
    if not np.allclose(a.sum(axis=(0, 1)), frozen, atol=1.0e-9, rtol=0):
        raise ArithmeticError("冻结响应库与整场光斑不一致")
    sectors = s.sector[ix]
    demand = np.stack([a[sectors == k, 0, :].sum(axis=0) for k in range(16)])
    quota = quotas(demand, caps)
    np.savez_compressed(
        root / "quotas.npz", caps=caps, amount=quota, demand=demand, gridCells=np.flatnonzero(keep)
    )
    tic = time.perf_counter()
    fixed = np.full(len(ix), -1, int)
    quota_solves = []
    for k in range(16):
        sub = sectors == k
        if not sub.any():
            continue
        # Columns with no demand impose no restriction on this sector.
        rows = demand[k] > quota[k] + 1.0e-12
        part = solve(np.ascontiguousarray(a[sub][:, :, rows]), power[sub], quota[k, rows], seconds=3.0)
        fixed[sub] = part.choice
        quota_solves.append(
            dict(
                sector=PANEL_NAMES[k],
                status=part.status,
                seconds=part.elapsed,
                upperMW=part.bound,
                powerMW=part.power,
                rounds=part.rounds,
            )
        )
        used, _ = selected(part.choice, a[sub], power[sub])
        if (used > quota[k] + 1.0e-8).any():
            raise ArithmeticError("固定方案超过本区配额")
    old = time.perf_counter() - tic
    tic = time.perf_counter()
    refill = improve(fixed.copy(), a, power, caps, np.argsort(-power[:, 0], kind="stable"))
    extra = time.perf_counter() - tic
    full = solve(a, power, caps, warm=refill, seconds=12.0)
    results = []
    center = np.c_[22.5 * (s.sector + 0.5), np.full(s.n, rec.center[2])]
    for title, choice, elapsed in (
        ("center", np.zeros(len(ix), int), 0.0),
        ("fixed", fixed, old),
        ("reclaim", refill, old + extra),
        ("coordinated", full.choice, full.elapsed),
    ):
        progress("联合复核 · " + title)
        pose = center if title == "center" else base
        on = np.zeros(s.n, bool)
        on[ix[choice >= 0]] = True
        record, newtemp = review(s, sc, flow, pose, on, initial, "B")
        load, mw = selected(choice, a, power)
        if title != "center" and (load > caps + 1.0e-8).any():
            raise ArithmeticError("冻结配额解违反容量")
        frozen_power = None if title == "center" else mw
        hit = (title == "coordinated" and "timeout" in full.status) or (
            title in ("fixed", "reclaim") and any("timeout" in x["status"] for x in quota_solves)
        )
        if hit:
            record.update(passed=False, reason="预算内未完成配额复算")
        results.append(
            dict(
                record,
                id=title,
                timedOut=hit,
                quotaSolves=quota_solves if title in ("fixed", "reclaim") else [],
                label={
                    "center": "全镜屏中心基准",
                    "fixed": "分区固定额度",
                    "reclaim": "剩余额度回收",
                    "coordinated": "全场协调",
                }[title],
                solveSeconds=elapsed,
                linearMW=frozen_power,
                linearUpperMW=full.bound if title == "coordinated" else None,
                status=full.status if title == "coordinated" else "reference",
                budgetExcess=float(np.max(quota.sum(axis=0) - caps)),
                **save_plan(s, root, title, pose, on),
            )
        )
    return results


def replay(s, cfg, sc, panel, best, root, progress):
    from ..hami_v4.archive import pack, publish, tables
    from ..hami_v4.dispatch import analyze, effect
    from ..hami_v4.exchange import load_scene
    from ..hami_v4.field import Control, prepare

    if not best:
        return [dict(panel=panel, mode="C", reason="未找到全场背景下通过联算的基准，未发布动态结果")]
    power, label, pose, on = best
    flows = np.asarray(cfg["flow"])
    b, _, _, state = context(s, pose, on, flows)
    plan = Plan(
        s,
        sc,
        pose,
        on,
        flows,
        state,
        [incident(b, g, on) for g in s.grids],
        dict(plan_id=key(pose, on), reference=label),
    )
    idx = np.flatnonzero((s.sector == PANEL_NAMES.index(panel)) & on)
    if not len(idx):
        return [dict(panel=panel, mode="C", reason="基准未投入本区可调镜")]
    g = s.grids[0]
    own = np.flatnonzero(g.panel == PANEL_NAMES.index(panel))
    tight = own[np.argmin((sc.check * sc.grid(g, s.model.rec, means(state), flows) - plan.q[0])[own])]
    contribution = b.at(g, np.array([tight]))[:, 0]
    order = idx[np.argsort(-contribution[idx], kind="stable")]
    actions = [Control("base", on, pose, "采用已复核的联合热工镜单")]
    conservative = max(1, round(cfg["reserve"] * len(order)))
    levels = sorted(set(min(len(order), x) for x in (1, 5, 15, 32, 64, 125, 250, 425, 650, 900, len(order))))
    for k in levels:
        mask = on.copy()
        mask[order[:k]] = False
        actions.append(Control("cut" + str(k), mask, pose, "本区热点贡献顺序撤镜"))
    mask = on.copy()
    mask[order[:conservative]] = False
    actions.append(Control("reserve" + str(conservative), mask, pose, "模拟保守预撤"))
    result = []
    # A published, deterministic (0 s early) APS schedule is replayed unchanged
    # in the six-second perturbation. The rolling branch receives no future observation.
    fixed = None
    for edge in (0, 6):
        tic = time.perf_counter()
        identifier = f"C-{panel}-{edge}"
        folder = root / identifier
        folder.mkdir()
        progress("双路动态回放 · " + identifier)
        args = dict(cfg, early=edge, dispatch="all", mode="single")
        bank = prepare(plan, args, progress, fixed=actions)
        bank.cons = len(actions) - 1
        if fixed is None:
            # Initial comparison rule is independent of the actual future.
            fixed = [
                dict(effect(bank, 75, min(6, len(actions) - 2)), before=0, reason="固定动作 · 预先指定"),
                dict(effect(bank, 150, 0), before=min(6, len(actions) - 2), reason="固定回投"),
            ]
        records, obs = analyze(bank, progress, frozen=fixed)
        record = pack(identifier, bank, records, obs)
        record["case"] = identifier
        record["allowedSector"] = panel
        record["fixedSource"] = "预设 75 秒撤镜、150 秒回投" if not edge else "名义 APS 原动作时序"
        tables(folder, record, bank, records)
        publish(folder, record, tic)
        scene = load_scene(folder, identifier)
        fixed = records["aps"]["commands"]
        compared = []
        for name, item in records.items():
            summary = item["summary"]
            compared.append(
                dict(
                    summary,
                    branch=name,
                    feasible=bool(summary["passed"] and summary["valid"]),
                    inventory=item["inventory"],
                    trialCount=len(item["trials"]),
                    maxDecisionSeconds=max((v["elapsed"] for v in item["decisions"]), default=None),
                )
            )
        energies = {r["branch"]: r["energy"] for r in compared if r["feasible"]}
        result.append(
            dict(
                id=identifier,
                sha=scene.signature,
                panel=panel,
                reference=label,
                mode="C",
                edge=edge,
                fixedSource=record["fixedSource"],
                candidateCount=len(actions),
                actions="只改本扇区投撤，动作延迟按场景值，停放水平，不声称实物轨迹",
                branches=compared,
                feasibleEnergyDifferencesMWh=[
                    dict(a=a, b=b, difference=energies[a] - energies[b]) for a, b in combinations(energies, 2)
                ],
            )
        )
    return result


def execute(folder, *, scenario="S3-P0", flow=(426.8, 426.8), dni=800.0, unavailable=(), progress=print):
    from ..hami_v4.resources import ensure_capacity
    from ..hami_v4.spec import source_hash
    from .forecast import BUDGET

    tic = time.perf_counter()
    root = Path(folder)
    root.mkdir(exist_ok=False, parents=True)
    synthetic = bool(os.getenv("HAMI_V5_SYNTHETIC"))
    config = dict(
        optics="joint-rect/1",
        scope="all_panels",
        modifier="combined",
        a=0.012,
        b=0.12,
        flow=list(flow),
        dni=dni,
        unavailable=list(unavailable),
        scenario=scenario,
        dispatch="all",
        mode="single",
    )
    if synthetic:
        config.update(
            source="custom",
            mean_kw=30.0,
            b=0.25,
            tail=540,
            cloud=dict(x=0.0, y=300.0, speed=4.0, heading=90.0, radius=555.0, depth=0.8),
        )
    cfg, sc = normalize(config)
    s = static_snapshot(cfg)
    ensure_capacity(root, 4 if s.n > 1000 else 1)
    base = s.pose[s.sector]
    ref = beams(s, base, on=s.available)
    flow = np.asarray(cfg["flow"])
    initial = context(s, base, s.mask[0] & s.available, flow)[-1]
    identity = dict(
        schema=PROTOCOL,
        dataset="synthetic" if synthetic else "candidate",
        snapshot=s.signature,
        layoutSha256=s.meta["layout_sha256"],
        mirrors=s.n,
        available=int(s.available.sum()),
        daylight=s.start.isoformat(),
        sun=s.vector,
        dni=s.dni,
        scenarioId=sc.id,
        cfg=cfg,
        initial=initial,
        reference=key(base, s.available),
        scales=SCALES,
        source=source_hash(),
        algorithm=sha(Path(__file__)),
        optics=vars(s.model.review),
    )
    experiment = digest(identity)
    write(root / "input.json", dict(identity, experiment=experiment))
    meta, rows, dynamics, best = {}, [], [], {}
    for name in PANELS:
        local, meta[name], best[name] = compare_local(s, sc, flow, initial, ref, root, name, progress)
        rows.extend(local)
        write(root / (name + "-static.json"), clean(dict(meta=meta[name], rows=local)))
    csv_out(root / "scan.csv", [item for p in PANELS for item in meta[p]["scan"]])
    coordination = pool(s, sc, flow, initial, root, progress)
    write(root / "coordination.json", clean(coordination))
    for name in PANELS:
        dynamics.extend(replay(s, cfg, sc, name, best[name], root, progress))
    result = clean(
        dict(
            schema=PROTOCOL,
            experiment=experiment,
            panels=list(PANEL_NAMES),
            inputs=identity,
            meta=meta,
            static=rows,
            allocation=coordination,
            dynamic=dynamics,
            oracle=small_test(),
            duration=time.perf_counter() - tic,
            boundaries=[
                DATA_NOTE,
                "模式 0 忽略局部容量，A 冻结初始温度，B 重算两路稳态，C 从已复核 B 镜单开始",
                "名义 DNI 算目标，另验 +0.5% 研究扰动。无厂方校准。扫描为全屏假设限值。",
                "0 和 A 共用参考响应。B 同时更新背景及被选镜的联合可见比例，每轮上界仅对该轮线性模型成立。",
                "扫描首档是离散观测。改瞄按相对独立选优计，另列相对 B00 的变动。未证明必须撤出。",
                "额度实验采用同一 B00 单瞄点和冻结系数，屏中心全投仅为对照。未获解不等于不可行。",
                "动态为 V4 分批投撤模型，库存另列敏感性。无实物扫掠、应力和疲劳证据。",
            ],
            liveBudget=dict(maxFineChecks=2, seconds=BUDGET),
            tolerance=sc.cfg["thermal"],
            approved=False,
            notice="离线研究，不能用于指令或工程验收",
        )
    )
    write(root / "comparison.json", result)
    csv_out(
        root / "comparison.csv",
        [
            {k: v for k, v in row.items() if not isinstance(v, (list, dict))}
            for row in result["static"] + result["allocation"]
        ],
    )
    csv_out(
        root / "cross-screen.csv",
        [
            dict(id=row["id"], sector=PANEL_NAMES[i], panel=PANEL_NAMES[j], absorbed_MW=value)
            for row in result["static"] + result["allocation"]
            for i, values in enumerate(row.get("matrixMW", ()))
            for j, value in enumerate(values)
        ],
    )
    write(
        root / "manifest.json",
        dict(
            experiment=experiment,
            files={p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob("*")) if p.is_file()},
        ),
    )
    return result


def cli():
    from ..hami_v4.resources import limit

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="新的独立目录")
    p.add_argument("--scenario", default="S3-P0")
    p.add_argument("--dni", type=float, default=800.0)
    p.add_argument("--flow", nargs=2, type=float, default=(426.8, 426.8))
    args = p.parse_args()
    limit()
    result = execute(args.out, scenario=args.scenario, dni=args.dni, flow=args.flow)
    from .research import bundle

    signature = bundle(args.out, args.out / "comparison.zip")
    (args.out / "comparison.sha256").write_text(signature + "\n")
    print(result["experiment"], len(result["static"]), len(result["dynamic"]), result["duration"])


if __name__ == "__main__":
    cli()
