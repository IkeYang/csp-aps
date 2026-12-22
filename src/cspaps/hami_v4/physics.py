"""Forward model for pump response, two salt trains and full-cylinder optical audit."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from ..hami import PATH_INDEX, SALT_CP_J_KG_K, SALT_INLET_C, SALT_OUTLET_DESIGN_C
from ..hami_v3.common import means
from ..hami_v3.event_audit import duration
from .field import locate


@dataclass
class Environment:
    t: np.ndarray
    phase: np.ndarray
    flow: np.ndarray
    demand: np.ndarray
    delayed: np.ndarray
    lo: np.ndarray
    frac: np.ndarray
    midflow: np.ndarray
    issue: float


def pump_ramp(start, targets, dt, up, down):
    flow = np.empty_like(targets, dtype=float)
    flow[0] = start
    mean = flow.copy()
    for i in range(len(targets) - 1):
        gap = targets[i] - flow[i]
        slope = np.where(gap > 0, up, down)
        flow[i + 1] = flow[i] + np.clip(gap, -down * dt, up * dt)
        moving = np.divide(np.abs(gap), slope, out=np.full_like(gap, dt), where=slope > 0)
        # Exact mean flow, including fractions of a step after reaching setpoint.
        mean[i] = flow[i + 1] - (flow[i + 1] - flow[i]) * np.minimum(moving, dt) / (2 * dt)
    mean[-1] = flow[-1]
    return flow, mean


def environment(bank, end, *, issue=None, observed=None):
    """Exogenous pump policy uses measured baseline branch loading, independent of APS actions."""
    cfg = bank.cfg
    dt = cfg["dt"]
    ts = np.arange(0, end + dt / 2, dt)
    sky = bank.sky
    if issue is None:
        phase = sky.phase(ts)
    else:
        if observed is None:
            raise ValueError("预测缺少已发布的观测")
        index = int(round(issue / dt))
        phase = np.empty(len(ts))
        # Never pass actual future DNI or pump requests to the predictor.
        phase[: index + 1] = observed.phase[: index + 1]
        ahead = ts[index + 1 :]
        actual = phase[index]
        # Once the changed edge has been observed, derive the revised travel
        # speed from that observation and the subsequently published forecast.
        if actual > issue + 1.0e-9:
            phase[index + 1 :] = ahead + actual - issue
        else:
            lead = sky.phase(ahead, cfg["lookahead"]) - ahead
            phase[index + 1 :] = ahead + lead * np.minimum(1, (ahead - issue) / 6)
    lo, f = sky.interval(phase)
    clear = bank.plan.flows
    heat = bank.thermal[0]
    nominal = (heat[lo] * (1 - f[:, None]) + heat[lo + 1] * f[:, None])[:, PATH_INDEX].sum(axis=2)
    fraction = np.divide(nominal, nominal[0], out=np.ones_like(nominal), where=nominal[0] > 0)
    if cfg["pump"] == "constant":
        demand = np.tile(clear, (len(ts), 1))
    elif cfg["targets"]:
        targets = np.array(cfg["targets"])
        demand = np.column_stack([np.interp(ts, targets[:, 0], targets[:, i]) for i in (1, 2)])
    else:
        demand = clear * np.clip(fraction, 0.25, 1)
    if cfg.get("pump_period"):
        # Sample and hold BEFORE transport lag. At forecast time, the sampler
        # remains aligned to the physical event clock, never to the issue time.
        period, offset = cfg["pump_period"], cfg["pump_phase"]
        if period % dt or offset % dt or not 0 <= offset < period:
            raise ValueError("泵目标刷新时钟与热工步长不匹配")
        cycle, first = int(period/dt), int(offset/dt)
        ticks = np.arange(len(ts))
        sample = ((ticks-first)//cycle)*cycle + first
        demand = demand[np.maximum(sample, 0)]
        demand[:first] = clear
    lag = int(round(cfg["pump_delay"] / dt))
    delayed = demand[np.maximum(np.arange(len(ts)) - lag, 0)].copy()
    delayed[:lag] = clear
    flow, mid = pump_ramp(clear, delayed, dt, cfg["up"], cfg["down"])
    if issue is not None:
        if not np.allclose(flow[index], observed.flow[index], atol=1.0e-9, rtol=0):
            raise ArithmeticError("预测初始流量与已知状态不符")
    return Environment(ts, phase, flow, demand, delayed, lo, f, mid, issue)


@njit(cache=True, nogil=True)
def advance(t, temp, flow, heat, inventory, paths):
    """Exact 8-stage mixed tank response with step-mean flow and absorbed power."""
    a = np.empty((len(t), 2, 8))
    a[0] = temp
    eq = np.empty(8)
    f = np.empty(8)
    for i in range(1, len(t)):
        dt = t[i] - t[i - 1]
        if dt == 0:
            a[i] = a[i - 1]
            continue
        for branch in range(2):
            rate = flow[i - 1, branch]
            x = rate * dt / inventory
            f[0] = np.exp(-x)
            T = SALT_INLET_C
            for j in range(8):
                idx = paths[branch, j]
                T += (heat[i - 1, idx] + heat[i, idx]) * 0.5e6 / (rate * SALT_CP_J_KG_K)
                eq[j] = T
                if j:
                    f[j] = f[j - 1] * x / j
                y = T
                for m in range(j + 1):
                    y += f[m] * (a[i - 1, branch, j - m] - eq[j - m])
                a[i, branch, j] = y
    return a


@njit(cache=True, nogil=True)
def scan(actions, lo, frac, lookup, panel, shape, mult, check, work):
    n = len(actions)
    values = np.full((n, 7), np.nan)
    ids = np.full((n, 4), -1)
    for i in range(n):
        low = lookup[actions[i], lo[i]]
        high = lookup[actions[i], lo[i] + 1]
        margin = np.inf
        raw = np.inf
        working = np.inf
        peak = -1.0
        ratio = -1.0
        for k in range(len(shape)):
            q = low[k] + frac[i] * (high[k] - low[k])
            L = shape[k] * mult[i, panel[k]]
            if q > peak:
                peak = q
                ids[i, 0] = k
            if not np.isfinite(L):
                continue
            if L > 0 and q > ratio * L:
                ratio = q / L
                ids[i, 1] = k
            if check * L - q < margin:
                margin = check * L - q
                ids[i, 2] = k
                values[i, 4] = q
                values[i, 5] = L
            if L - q < raw:
                raw = L - q
                ids[i, 3] = k
            working = min(working, work * L - q)
        values[i, 0] = peak
        if ratio >= 0:
            values[i, 1] = ratio
        if np.isfinite(margin):
            values[i, 2] = margin
            values[i, 3] = raw
            values[i, 6] = working
    return values, ids


@njit(cache=True, nogil=True)
def interval_over(ts, actions, lo, frac, q, panel, shape, mult, limit):
    """Duration and first/last crossing under same-cell linear interpolation, union over cells."""
    total = 0.0
    first = np.inf
    final = -np.inf
    first_id = -1
    for i in range(1, len(ts)):
        if ts[i] == ts[i - 1]:
            continue
        u = i - 1
        left = 0.0
        right = 1.0
        ca = actions[u]
        for j in range(len(shape)):
            p = panel[j]
            a = (
                q[ca, lo[u], j]
                + frac[u] * (q[ca, lo[u] + 1, j] - q[ca, lo[u], j])
                - limit * shape[j] * mult[u, p]
            )
            b = (
                q[ca, lo[i], j]
                + frac[i] * (q[ca, lo[i] + 1, j] - q[ca, lo[i], j])
                - limit * shape[j] * mult[i, p]
            )
            if not np.isfinite(a + b) or (a <= 0 and b <= 0):
                continue
            if a > 0:
                left = max(left, 1.0 if b >= 0 else a / (a - b))
                start = ts[u]
            else:
                right = min(right, a / (a - b))
                start = ts[u] + a / (a - b) * (ts[i] - ts[u])
            if start < first:
                first = start
                first_id = j
        total += (ts[i] - ts[u]) * min(1.0, left + 1.0 - right)
        if right < 1.0:
            final = ts[i]
        elif left > 0:
            final = ts[u] + left * (ts[i] - ts[u])
    return total, first, final, first_id


def clock(times, events, initial):
    """Insert a before/after pair at every effective change. Send/ack do not change optics."""
    events = sorted((t, a) for t, a in events if times[0] <= t <= times[-1])
    updates = {}
    last = initial
    previous_time = None
    for t, a in events:
        if t == previous_time:
            raise ValueError("同一时刻存在冲突指令")
        previous_time = t
        if last != a:
            updates[t] = a
            last = a
    if not updates:
        return np.arange(len(times)), np.full(len(times), initial, dtype=int)
    indices = np.searchsorted(times, list(updates))
    if not np.allclose(times[indices], list(updates), atol=1.0e-9, rtol=0):
        raise ValueError("生效时刻未落在时间网格")
    rows = np.insert(np.arange(len(times)), indices, indices)
    changes = indices + np.arange(len(indices)) + 1
    actions = np.repeat(np.r_[initial, list(updates.values())], np.diff(np.r_[0, changes, len(rows)]))
    return rows, actions


@dataclass
class Forecast:
    t: np.ndarray
    state: np.ndarray
    phase: np.ndarray
    f: np.ndarray
    flow: np.ndarray
    load: np.ndarray
    power: np.ndarray
    temp: np.ndarray
    mult: np.ndarray
    valid: np.ndarray
    values: np.ndarray
    ids: np.ndarray
    i: np.ndarray
    summary: dict


def simulate(bank, env, start, end, initial, temp, events, *, details=True):
    cfg = bank.cfg
    dt = cfg["dt"]
    begin = round(start / dt)
    indices, actions = clock(env.t[begin : round(end / dt) + 1], events, initial)
    indices += begin
    t = env.t[indices]
    lo, f = env.lo[indices], env.frac[indices]
    flow = env.flow[indices]
    load = bank.thermal[actions, lo] * (1 - f[:, None]) + bank.thermal[actions, lo + 1] * f[:, None]
    power = load.sum(axis=1)
    salt = advance(t, temp, env.midflow[indices], load, cfg["inventory"], PATH_INDEX)
    mult, valid = bank.sc.correction_array(means(salt), flow)
    v, k = scan(actions, lo, f, bank.q, bank.panel, bank.shape, mult, bank.sc.check, bank.sc.work)
    hot = salt[:, :, -1]
    left = v[:, 2]
    raw = v[:, 3]
    counts = bank.counts[actions]
    valid = valid.all(axis=1)
    ok = valid & np.isfinite(left) & (left >= 0) & (hot.max(axis=1) <= SALT_OUTLET_DESIGN_C)
    energy = float(np.sum(np.diff(t) * (power[1:] + power[:-1]) * 0.5) / 3600)
    passed = bool(ok.all())
    imin = int(np.nanargmin(left)) if np.isfinite(left).any() else 0
    idx = int(np.argmax(~ok)) if not passed else -1
    summary = dict(
        passed=passed,
        valid=bool(valid.all()),
        energy=energy,
        min_left=float(left[imin]),
        first=None if passed else float(t[idx]),
        first_index=idx,
        peak_a=hot[:, 0].max(),
        peak_b=hot[:, 1].max(),
    )
    if details:
        reasons = []
        if not valid.all():
            reasons.append("invalid_domain")
        if np.any(left < 0):
            reasons.append("local_AFD")
        if np.any(raw < 0):
            reasons.append("over_raw")
        if hot.max() > SALT_OUTLET_DESIGN_C:
            reasons.append("temperature")
        loc = locate(bank, k[imin, 2]) if k[imin, 2] >= 0 else None
        first_id = None
        for name, factor in (("optical", bank.sc.check), ("raw", 1.0)):
            total, first, final, cell = interval_over(
                t, actions, lo, f, bank.q, bank.panel, bank.shape, mult, factor
            )
            if np.isfinite(first) and name == "optical":
                first_id = locate(bank, cell)
            summary.update(
                {
                    name + "_s": total,
                    "first_" + name: first if np.isfinite(first) else None,
                    "last_" + name: final if np.isfinite(final) else None,
                }
            )
        overheat, start_heat, end_heat = duration(t, hot - SALT_OUTLET_DESIGN_C)
        summary.update(
            reasons=reasons,
            first_location=first_id,
            worst=loc,
            tight_s=t[imin],
            min_raw=np.nanmin(raw) if np.isfinite(raw).any() else None,
            peak_fd=v[:, 0].max(),
            max_afd=np.nanmax(v[:, 1]) if np.isfinite(v[:, 1]).any() else None,
            mean_online=np.dot(np.diff(t), counts[:-1]) / (end - start) if end > start else counts[0],
            min_online=counts.min(),
            max_online=counts.max(),
            final_online=counts[-1],
            peak_a_s=t[hot[:, 0].argmax()],
            peak_b_s=t[hot[:, 1].argmax()],
            temperature_s=overheat,
            first_temperature=start_heat,
            last_temperature=end_heat,
            invalid_s=np.dot(np.diff(t), (~valid[:-1]).astype(float)),
        )
        boundaries = [
            d
            for d in [
                summary["first_optical"],
                start_heat,
                t[np.argmax(~valid)] if not valid.all() else None,
                summary["first"],
            ]
            if d is not None
        ]
        if boundaries:
            summary["first"] = min(boundaries)
        if (
            summary["first"] is not None
            and start_heat is not None
            and start_heat <= summary["first"] + 1.0e-8
        ):
            # Use the first root, not the hotter outlet at the next sample.
            starts = [duration(t, values - SALT_OUTLET_DESIGN_C)[1] for values in hot.T]
            branch = min((v, i) for i, v in enumerate(starts) if v is not None)[1]
            summary["first_constraint"] = ("W8", "E8")[branch] + " 出口温度"
        elif not passed and (idx >= 0 and not valid[idx]):
            summary["first_constraint"] = "状态有效域"
        else:
            summary["first_constraint"] = first_id["panel"] + " 复核线" if first_id else None
    return Forecast(
        t, actions, env.phase[indices], f, flow, load, power, salt, mult, valid, v, k, indices, summary
    )
