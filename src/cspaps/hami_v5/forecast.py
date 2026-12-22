"""Rolling hold assessment and finite V4 E1 action comparison.

Forecasts start from the published sampled state. Forecast weather and the
delayed pump command history are separate inputs. Policy records are advisory.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from threading import Lock

import numpy as np

from ..hami import SALT_OUTLET_DESIGN_C
from ..hami_v3.common import location
from ..hami_v4.field import candidates
from .events import (LEAD, TRAVEL, trajectory, event_times, interpolate, right_indices,
                     thermal_path, weights)
from ..hami_v4.plans import Plan
from ..hami_v4.spec import HORIZON, PERIOD
from .gpu_optics import GPU_MARGIN_KW, Projector
from .model import Control, DayModel, Optics, Weather

PREVIEWS = (0, 30, 60, 120, 180)
FLOW_DOMAIN = "两路熔盐流量或温度超出模拟 AFD 有效域"
ADVISORY_BUFFER = 5.0
BUDGET = 12.0
LEVELS = (0, 1, 2)


@dataclass(frozen=True)
class Seed:
    seconds: float
    optics: Optics
    temp: np.ndarray
    flow: np.ndarray
    clock: tuple
    setpoints: tuple
    weather: Weather
    session: str
    seq: int
    issued: float
    generation: int
    moving: bool = False


@dataclass(frozen=True)
class Intervention:
    control: Control
    label: str
    origin: str
    start: float
    end: float
    reason: str
    changed: tuple
    off: int
    aim: int

    left: bool = False

    def at(self, t, ctrl0):
        return trajectory(ctrl0, self.control, self.start, self.end, t, before=self.left)


@dataclass
class Trial:
    label: str
    intervention: Intervention | None
    ts: np.ndarray
    knots: np.ndarray
    optics: list
    temp: np.ndarray
    flow: np.ndarray
    cold: np.ndarray
    tight: list
    total_mw: np.ndarray
    valid: bool
    summary: dict


    def sample(self, offset):
        return right_indices(self.ts, self.ts[0] + np.asarray(offset))


def critical_rows(model, qs, factors, ts, knots, levels):
    """Audit all paired rows. Track same-cell roots, not roots between minima
    of different cells. Over-threshold portions within a linear segment form
    a prefix and/or a suffix. Take their union, including both salt outlets.
    """
    margins = np.full(len(ts), np.inf)
    raw = np.full(len(ts), np.inf)
    spots = [(0, 0, 0.0, 0.0)] * len(ts)
    peaks = np.zeros(len(ts))
    capacities = np.full(len(ts), -np.inf)
    lo, hi, w = weights(knots, ts)
    previous = {}
    spans = Crossings(ts)
    extended = (*levels,-1) if getattr(qs[0],"audit",None) is not None else levels
    for j in range(len(ts)):
        for k, level in enumerate(extended):
            if level == -1:
                g, shape = model.witness, model.witness_shape
                base, end = qs[lo[j]].audit, qs[hi[j]].audit
            else:
                g, shape = model.s.grids[level], model.shapes[level]
                base, end = qs[lo[j]].q[k], qs[hi[j]].q[k]
            q = base if w[j] == 0 else base + w[j] * (end - base)
            d = shape * factors[j, g.panel]
            m = model.sc.check * d - q
            ix = int(m.argmin())
            if m[ix] < margins[j]:
                margins[j] = m[ix]
                spots[j] = (level, ix, float(q[ix]), float(d[ix]))
            raw[j] = min(raw[j], float((d - q).min()))
            peaks[j] = max(peaks[j], float(q.max()))
            if np.all(d > 0):
                capacities[j] = max(capacities[j], float((q / d).max()))
            elif (d > 0).any():
                capacities[j] = max(capacities[j], float((q[d > 0] / d[d > 0]).max()))
            if not np.isfinite(m[ix]) or np.any(d < 0) or not np.isfinite(q).all():
                raise ValueError("通量或限值包含无效单元")
            if margins[j] < 0 or (j and margins[j-1] < 0):
                spans.include(j, previous.get(k), m, "afd", g)
            previous[k] = m
    return margins, raw, spots, peaks, capacities, spans


class Crossings:
    """Exact sign intervals for the piecewise-linear audit surrogate."""

    def __init__(self, ts):
        self.ts = ts
        self.prefix = np.zeros(len(ts))
        self.suffix = np.ones(len(ts))
        self.first = None

    def include(self, j, a, b, kind, grid=None):
        now = self.ts[j]
        dt = now - self.ts[j-1] if j else 0.
        index = int(b.argmin())
        if dt and a is not None:
            if self.prefix[j] < 1 and a.min() < 0:
                i = a < 0
                self.prefix[j] = (1. if np.any(b[i] <= 0) else
                                  max(self.prefix[j], float(np.max(a[i] / (a[i] - b[i])))))
            i = np.flatnonzero(b < 0)
            if not len(i):
                return
            start = np.zeros(len(i))
            added = a[i] > 0
            u = i[added]
            start[added] = a[u] / (a[u] - b[u])
            first = int(start.argmin())
            self.suffix[j] = min(self.suffix[j], start[first])
            index = int(i[first])
            now -= dt * (1 - start[first])
        elif b[index] >= 0:
            return
        if self.first is None or now < self.first[0]:
            name = location(grid, index)["panel"] if grid is not None else ("W8", "E8")[index]
            self.first = (float(now), kind, name)

    @property
    def duration(self):
        return float(np.dot(np.diff(self.ts), np.minimum(1., 1 + self.prefix[1:] - self.suffix[1:])))


class Forecast:
    def __init__(self, model: DayModel, threads=3):
        self.m = model
        self.pool = ThreadPoolExecutor(max_workers=max(1, min(4, threads)), thread_name_prefix="hami-optics")
        self.cache, self.cache_lock = OrderedDict(), Lock()
        self.projector = Projector(model.s.grids)

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)

    def _at(self, sec, seed, action, levels, exact=False):
        ctrl0, w = seed.optics.ctrl, seed.weather
        phase = w.phase_at(sec, seed.seconds)
        cache_key = (self.m.s.signature, self.m.review, sec % 86400, w.version if phase is not None else None, phase, ctrl0.id, levels, exact)
        with self.cache_lock:
            origin = self.cache.get(cache_key)
            if origin is not None:
                self.cache.move_to_end(cache_key)
        if origin is None:
            origin = self.m.optical(sec, ctrl0, w, levels, issue=seed.seconds, projector=self.projector, exact=exact)
            with self.cache_lock:
                self.cache[cache_key] = origin
                if len(self.cache) > 70:
                    self.cache.popitem(last=False)
        ctrl = action.at(sec, ctrl0) if action else ctrl0
        return self.m.variant(origin, ctrl, levels, projector=None if exact else self.projector)

    def _knots(self, seed, action):
        t0, t1 = seed.seconds, seed.seconds + HORIZON
        w = seed.weather
        steptime = 30
        visible = (w.settings["weather"] != "clear"
                   and t0 < w.since + max(float(w.sky.end) + 8, w.sky.knots[-1]) and t1 > w.since)
        times = {t0 + p for p in PREVIEWS}
        times.update(float(t) for t in range(math.ceil(t0 / steptime) * steptime, int(t1), steptime))
        if visible:
            phase0 = float(w.sky.phase(t0 - w.since))
            delta = max(0.0, phase0 - (t0 - w.since))
            times.update(t for i in w.sky.knots if t0 < (t := w.since + float(i) - delta) < t1
                         and i <= w.sky.end + 10)
        if hasattr(self.m, "switches"):
            day = math.floor(t0 / 86400) * 86400
            times.update(day + at for at in (*self.m.switches, self.m.cutoff) if t0 < day + at < t1)
        jumps = ()
        if action is not None:
            if action.end < action.start:
                raise ValueError("动作到位早于开始")
            times.update(t for t in (action.start, action.end) if t0 <= t <= t1)
            if action.aim:
                times.update(t for t in np.arange(action.start, action.end, .5) if t0 < t < t1)
            jumps = (action.end,)
        return event_times(t0, t1, times, jumps, step=HORIZON)

    def _sample(self, seed, action, levels, exact):
        knots = self._knots(seed, action)
        def observe(i):
            left = i + 1 < len(knots) and knots[i] == knots[i + 1]
            return self._at(float(knots[i]), seed, replace(action, left=True) if left else action, levels, exact)
        data = list(self.pool.map(observe, range(len(knots))))
        # Smooth slews can create a peak between endpoints. Refine until the
        # sampled midpoint departs by <= 0.1 kW/m² in every retained grid,
        # or explicitly withhold the result. This is not a continuous proof.
        error = 0.
        if action and action.aim:
            pending = [(a, b, u, v) for a, b, u, v in zip(knots, knots[1:], data, data[1:])
                       if action.start <= a < b <= action.end]
            extra = []
            for depth in range(6):
                if not pending:
                    break
                mids = list(self.pool.map(lambda p: self._at(float((p[0]+p[1])/2), seed, action, levels, exact),
                                          pending))
                todo = []
                for (a, b, u, v), mid in zip(pending, mids):
                    t = (a+b)/2
                    extra.append((t, mid))
                    missed = max(float(np.max(abs(q-(x+y)*.5))) for x, y, q in zip(u.q, v.q, mid.q))
                    if getattr(mid,"audit",None) is not None:
                        missed = max(missed,float(np.max(abs(mid.audit-(u.audit+v.audit)*.5))))
                    if missed > .1:
                        todo.extend(((a, t, u, mid), (t, b, mid, v)))
                    else:
                        error = max(error, missed)
                pending = todo
            if pending:
                return knots, data, None
            ordered = sorted([*zip(knots, data), *extra], key=lambda x: x[0])
            knots = np.array([x[0] for x in ordered])
            data = [x[1] for x in ordered]
        return knots, data, error

    def trial(self, seed: Seed, action=None, levels=LEVELS, *, exact=False):
        base = self.m
        knots, data, residual = self._sample(seed, action, levels, exact)
        ts = event_times(seed.seconds, seed.seconds + HORIZON, knots, (action.end,) if action else ())
        h = interpolate(knots, np.stack([v.heat_mw for v in data]), ts)
        demand = interpolate(knots, np.stack([base.setpoint(o, seed.weather) for o in data]), ts)
        ts, h, flow, temp = thermal_path(ts, h, demand, seed.clock, seed.setpoints, seed.weather.settings,
                                         seed.flow, seed.temp, base.inventory)
        total = h.sum(axis=1)
        factors, valid = base.factor(temp, flow)
        label = action.label if action else "保持原镜位"
        summary = dict(label=label, feasible=False, sampled=len(ts), opticalKnots=len(knots),
                       mesh=[list(base.s.grids[i].shape) for i in levels], span=HORIZON,
                       profile="事件左右态独立复核，连续段线性插值，改瞄为假设轨迹",
                       slewResidual=residual, resolutionSeconds=float(np.diff(ts).max()),
                       absorbedMWh=float(np.dot(total[:-1] + total[1:], np.diff(ts)) / 7200))
        if not valid.all() or residual is None or not np.isfinite(factors).all():
            summary.update(state="invalid", reason="时域复核不足" if residual is None else FLOW_DOMAIN)
            return Trial(label, action, ts, knots, data, temp, flow, np.empty(0), [], total, False, summary)
        margins, raw, details, peaks, ratios, spans = critical_rows(base, data, factors, ts, knots, levels)
        out = temp[:, :, -1]
        outlet_gap = SALT_OUTLET_DESIGN_C - out.max(axis=1)
        violated = (margins < 0) | (outlet_gap < 0)
        # Near an active limit recompute with full double precision beams.
        if self.projector.enabled and not exact and levels == LEVELS:
            if (np.any(abs(margins) <= 2 * GPU_MARGIN_KW) or np.any(abs(outlet_gap) <= .004)):
                return self.trial(seed, action, levels, exact=True)
        j = int(margins.argmin())
        summary["footprints"] = "CPU float64" if exact or not self.projector.enabled else "CUDA validated"
        lev, cell, fd, afd = details[j]
        loc = location(base.witness if lev == -1 else base.s.grids[lev], cell)
        summary.update(tightSpace="独立检查点" if lev == -1 else "网格中心",
                       witnessCount=len(base.witness.panel) if hasattr(base,"witness") else 0,
                       verification="离散时空复核，未证明连续域")
        which, branch = np.unravel_index(out.argmax(), out.shape)
        temperature = float(out[which, branch])
        optical_seconds = spans.duration
        salt = Crossings(ts)
        gap = SALT_OUTLET_DESIGN_C - out
        for i, row in enumerate(gap):
            if outlet_gap[i] < 0 or (i and outlet_gap[i-1] < 0):
                for audit in (spans, salt):
                    audit.include(i, gap[i-1] if i else None, row, "temperature")
        exceed = None
        if spans.first:
            when, kind, area = spans.first
            exceed = dict(offset=float(when-ts[0]), at=base.civil(when), panel=area, kind=kind)
        summary.update(state="risk" if exceed else "hold", feasible=not bool(violated.any()),
                       minimum=float(margins[j]), rawMinimum=float(raw.min()), tightPanel=loc["panel"],
                       tightAz=float(loc["az_deg"]), tightZ=float(loc["z_m"]),
                       tightOffset=float(ts[j]-ts[0]), tightFD=fd, tightAFD=afd,
                       tightSide="left" if j+1 < len(ts) and ts[j] == ts[j+1] else "right",
                       peakFD=float(peaks.max()), maxUtil=float(ratios.max()) if np.isfinite(ratios.max()) else None,
                       outletPeak=temperature, outletPanel=("W8", "E8")[branch],
                       outletOffset=float(ts[which]-ts[0]), first=exceed,
                       branchPeaks=out.max(axis=0).tolist(), opticalSeconds=optical_seconds,
                       overheatSeconds=salt.duration, violationSeconds=spans.duration,
                       terminalPass=not bool(violated[-1]), atRiskSamples=int(violated.sum()))
        return Trial(label, action, ts, knots, data, temp, flow, margins, details, total, True, summary)

    def potential(self, seed, hold):
        base = self.m
        ctrl = seed.optics.ctrl
        now = seed.seconds
        next_t, next_ctrl = base.next_control(now)
        if now + 16 <= next_t <= now + HORIZON and next_ctrl.id != ctrl.id:
            ch = np.flatnonzero(ctrl.on != next_ctrl.on)  # include on mirrors changing aim
            aimed = np.flatnonzero(ctrl.on & next_ctrl.on & np.any(ctrl.pose != next_ctrl.pose, axis=1))
            ch = tuple(map(int, np.union1d(ch, aimed)))
            yield Intervention(next_ctrl, "按计划换单", "day", next_t - TRAVEL, next_t, "基准日计划的下一张已复核镜单",
                               ch, int(np.count_nonzero(ctrl.on & ~next_ctrl.on)), len(aimed))
        s = replace(base.s, vector=seed.optics.vector, dni=seed.optics.dni)
        p = Plan(s, base.sc, ctrl.pose, ctrl.on, seed.flow, seed.temp,
                 list(hold.optics[0].q), dict(plan_id=ctrl.id))
        actions, _ = candidates(p, base.cfg)
        threshold = now + BUDGET + max(LEAD, base.cfg["delay"])
        if hold.summary["first"] and hold.summary["first"]["offset"] <= threshold - now:
            return
        prio = ("cut32", "aim44", "cut125", "joint60", "cut250", "cut650")
        by_label = {c.label: c for c in actions}
        for name in prio:
            c = by_label.get(name)
            if c is None or c.plan == ctrl.id:
                continue
            aim = np.any(c.pose != ctrl.pose, axis=1) & c.on & ctrl.on
            rows = np.flatnonzero((c.on != ctrl.on) | aim)
            if not len(rows):
                continue
            yield Intervention(Control(c.plan, c.pose, c.on, ctrl.slot), c.label, "aps",
                               threshold - TRAVEL, threshold, c.reason, tuple(map(int, rows)),
                               int(np.count_nonzero(ctrl.on & ~c.on)), int(aim.sum()))

    def run(self, seed):
        mark = time.perf_counter()
        if seed.moving:
            return dict(state="invalid", reason="镜组正在切换，等独立姿态反馈后重新发布", previews={})
        if not (self.m.window(seed.seconds) and self.m.window(seed.seconds + HORIZON)):
            return dict(state="invalid", reason="前视窗口超出稳定通盐计划，启停模型待接入", previews={})
        hold = self.trial(seed)
        preview = {"hold": hold}
        recommendation = None
        counts = dict(screened=0, verified=0, verificationLimit=2, budgetSeconds=BUDGET, exhausted=False)
        summary = hold.summary
        status, reason = summary["state"], summary.get("reason")
        if hold.valid and summary["feasible"]:
            status = "watch" if summary["minimum"] <= ADVISORY_BUFFER else "hold"
            reason = ("模型预测满足复核，最紧处低于演示关注带" if status == "watch" else
                      "在保持实际镜位的假设下，逐格 AFD 与两路出口温度均通过模型复核")
        elif hold.valid:
            trials = []
            for action in self.potential(seed, hold):
                if time.perf_counter() - mark >= BUDGET * 0.68:
                    counts["exhausted"] = True
                    break
                a = self.trial(seed, action, (0,))
                counts["screened"] += 1
                if a.valid and a.summary["feasible"]:
                    trials.append(a)
            max_verified = 2
            for a in sorted(trials, key=lambda v: v.summary["absorbedMWh"], reverse=True):
                if time.perf_counter() - mark >= BUDGET * .87 or counts["verified"] >= max_verified:
                    counts["exhausted"] = True
                    break
                option = self.trial(seed, a.intervention)
                counts["verified"] += 1
                elapsed = time.perf_counter() - mark
                if option.valid and option.summary["feasible"] and option.intervention.start - seed.seconds > elapsed:
                    x = option.intervention
                    recommendation = dict(label=("按计划换单" if x.origin == "day" else
                                            "联合改瞄与撤镜" if x.aim and x.off else
                                            "调整扇区瞄准" if x.aim else "选择性撤镜"),
                                          origin=x.origin, reason=x.reason, indices=list(x.changed),
                                          off=x.off, aim=x.aim, startOffset=x.start - seed.seconds,
                                          effectiveOffset=x.end - seed.seconds, plan=x.control.id,
                                          forecast=option.summary)
                    preview["advice"] = option
                    break
            if recommendation:
                status = "plan" if recommendation["origin"] == "day" else "act"
                reason = ("保持旧单预计触线，按计划换单可通过本轮模型复核" if status == "plan" else
                          "保持镜位预计触线，已找到通过本轮模型复核的 APS 建议")
            else:
                status = "insufficient"
                reason = "保持镜位预计触线，本轮候选中暂无及时且通过复核的动作"
        return dict(state=status, reason=reason, hold=hold.summary, option=recommendation,
                    candidates=counts, previews=preview, elapsed=time.perf_counter() - mark)

    @staticmethod
    def preview_optics(trial: Trial, offset):
        if not trial.valid or offset not in PREVIEWS:
            raise ValueError("没有这项未来画面")
        selected = int(right_indices(trial.knots, trial.ts[0] + offset))
        if selected == len(trial.knots) or trial.knots[selected] != trial.ts[right_indices(trial.ts, trial.ts[0] + offset)]:
            raise ValueError("画面与预测时钟不匹配")
        return trial.optics[selected]

    def preview(self, trial: Trial, offset):
        from .ground import thumbnail
        o = self.preview_optics(trial, offset)
        view = self.m.view(o, trial.temp[right_indices(trial.ts, trial.ts[0] + offset)], trial.flow[right_indices(trial.ts, trial.ts[0] + offset)])
        # All five weather snapshots belong to this exact forecast publication.
        # No extra solver invocations and no look-ahead to subsequent observations.
        frames = []
        for at in PREVIEWS:
            o = self.preview_optics(trial, at)
            tile = thumbnail(o.dni, o.transmission, o.clouds, o.fraction)
            frames.append(dict(tile, offset=at, simAt=self.m.civil(trial.ts[right_indices(trial.ts, trial.ts[0] + at)])))
        return dict(view, groundStrip=frames)
