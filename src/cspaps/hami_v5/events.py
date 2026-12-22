"""Shared event clock for virtual actuators, thermal integration and audits.

A pair with the same timestamp is ordered (left limit, right state). All
public observation times use the right state. No epsilon shifts are used.
"""

from __future__ import annotations

import numpy as np

from ..hami import PATH_INDEX
from ..hami_v4.physics import advance

LEAD = 8.0
TRAVEL = 4.0


def trajectory(source, target, start, end, at, *, before=False):
    """Assumed rigid-axis aim interpolation. Masks change only at arrival."""
    if at >= end and not (before and at == end):
        return target
    if at <= start or start >= end:
        return source
    move = source.on & target.on & np.any(source.pose != target.pose, axis=1)
    if not move.any():
        return source
    f = (at - start) / (end - start)
    # Rest-to-rest quintic, shortest circular bearing and fixed pivot.
    f = f**3 * (10 + f * (-15 + 6 * f))
    pose = source.pose.astype(float, copy=True)
    delta = target.pose[move] - pose[move]
    delta[:, 0] = (delta[:, 0] + 180) % 360 - 180
    pose[move] += f * delta
    pose[move, 0] %= 360
    if f == 1.0:
        pose[move] = target.pose[move]
    return type(source).new(pose, source.on, source.slot)


def event_times(start, stop, boundaries=(), jumps=(), step=1.0):
    if not np.isfinite([start, stop, step]).all() or stop < start or step <= 0:
        raise ValueError("无效的事件时间窗")
    edges = {float(t) for t in jumps if start <= t <= stop}
    values = {start, stop, *(t for t in boundaries if start <= t <= stop), *edges}
    values.update(np.arange(start, stop, step))
    return np.array([t for t in sorted(values) for _ in range(1 + (t in edges))], float)


def right_indices(ts, seconds):
    """Look up by physical time, including duplicate/jump rows."""
    indices = np.searchsorted(ts, seconds, side="right") - 1
    if np.any(indices < 0) or not np.allclose(ts[indices], seconds, rtol=0, atol=1.0e-9):
        raise ValueError("时刻不在复核时轴")
    return indices


def weights(knots, ts):
    """Interpolate inside each continuous piece, never across paired rows."""
    lo = np.maximum(0, np.searchsorted(knots, ts, side="right") - 1)
    left = np.flatnonzero(np.diff(ts) == 0)
    exact = left[ts[left] == knots[lo[left]]]
    lo[exact] = np.searchsorted(knots, ts[exact], side="left")
    hi = np.minimum(lo + 1, len(knots) - 1)
    gap = knots[hi] - knots[lo]
    fraction = np.divide(ts - knots[lo], gap, out=np.zeros(len(ts)), where=gap > 0)
    return lo, hi, np.clip(fraction, 0, 1)


def interpolate(knots, values, ts):
    lo, hi, w = weights(knots, ts)
    return values[lo] + (values[hi] - values[lo]) * w[:, None]


def thermal_path(times, heat, demand, history, setpoints, settings, initial, temp, inventory):
    """1 s demand holds, split at delayed requests and actual ramp arrivals.

    A newly received command must never affect the interval on its left.
    Within an earlier history gap interpolate only between known commands.
    """
    delay = float(settings["pump_delay"])
    up, down = float(settings["up"]), float(settings["down"])
    if min(delay, up, down) < 0 or np.any(np.asarray(initial) <= 0) or inventory <= 0:
        raise ValueError("泵或通盐状态不在模型有效域")
    start, end = times[0], times[-1]
    delayed_changes = [x + delay for x in (*history, *times) if start < x + delay <= end]
    split = np.sort(np.r_[times, np.setdiff1d(delayed_changes, times)])
    delayed = split - delay
    targets = interpolate(times, demand, delayed)
    old = delayed < start
    if old.any():
        targets[old] = interpolate(np.asarray(history), np.asarray(setpoints), delayed[old])
    # A target arriving at a duplicate boundary applies on the right only.
    flow = np.asarray(initial, float)
    out_times, rates = [start], [flow]
    for i, dt in enumerate(np.diff(split)):
        diff = targets[i] - flow
        speed = np.where(diff >= 0, up, down)
        hit = np.divide(abs(diff), speed, out=np.full_like(diff, np.inf), where=speed > 0)
        for offset in sorted({h for h in hit if 1.0e-9 < h < dt - 1.0e-9}):
            out_times.append(split[i] + offset)
            rates.append(flow + np.clip(diff, -down * offset, up * offset))
        flow = flow + np.clip(diff, -down * dt, up * dt)
        out_times.append(split[i + 1])
        rates.append(flow)
    ts, flow = np.asarray(out_times), np.asarray(rates)
    if np.any(flow <= 0) or not np.isfinite(flow).all():
        raise ValueError("通盐流量无效，禁止推算出口")
    q = interpolate(times, heat, ts)
    mid = flow.copy()
    mid[:-1] = (flow[:-1] + flow[1:]) / 2
    return ts, q, flow, advance(ts, temp, mid, q, inventory, PATH_INDEX)
