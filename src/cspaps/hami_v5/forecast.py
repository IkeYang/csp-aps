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

from ..hami import PANEL_NAMES, PATH_INDEX, SALT_OUTLET_DESIGN_C
from ..hami_v3.common import location
from ..hami_v4.field import candidates
from ..hami_v4.physics import advance, pump_ramp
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

    def at(self, t, ctrl0):
        if t < self.start:
            return ctrl0
        if t >= self.end:
            return self.control
        if not self.aim:
            return ctrl0
        alpha = (t - self.start) / (self.end - self.start)
        delta = self.control.pose - ctrl0.pose
        pose = ctrl0.pose + alpha * delta
        return Control.new(pose, ctrl0.on, ctrl0.slot)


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


def critical_rows(model, qs, factors, ts, knots, levels):
    """Audit each sample and each retained surface cell using its own AFD."""
    margins = np.full(len(ts), np.inf)
    raw = np.full(len(ts), np.inf)
    spots = [(0, 0, 0.0, 0.0)] * len(ts)
    peaks = np.zeros(len(ts))
    capacities = np.zeros(len(ts))
    for j, sec in enumerate(ts):
        hi = min(len(knots) - 1, int(np.searchsorted(knots, sec, side="right")))
        lo = hi - 1
        w = np.clip((sec - knots[lo]) / (knots[hi] - knots[lo]), 0.0, 1.0)
        for k, level in enumerate(levels):
            g = model.s.grids[level]
            base = qs[lo].q[k]
            q = base + w * (qs[hi].q[k] - base)
            d = model.shapes[level] * factors[j, g.panel]
            m = model.sc.check * d - q
            ix = int(m.argmin())
            if m[ix] < margins[j]:
                margins[j] = m[ix]
                spots[j] = (level, ix, float(q[ix]), float(d[ix]))
            raw[j] = min(raw[j], float((d - q).min()))
            peaks[j] = max(peaks[j], float(q.max()))
            capacities[j] = max(capacities[j], float(np.divide(q, d, out=np.zeros_like(q), where=d > 0).max()))
    return margins, raw, spots, peaks, capacities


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
        cache_key = (sec % 86400, w.version if phase is not None else None, phase, ctrl0.id, levels, exact)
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
        if action is not None:
            # Two samples at the discrete on/off endpoint, plus every second
            # of continuous virtual reaim. Do not smear a stop over 30 s.
            times.update(float(t) for t in (*range(math.floor(action.start), math.ceil(action.end) + 1),
                                            action.start, action.end - 0.00001, action.end)
                         if t0 < t < t1)
        return np.array(sorted(times))

    def trial(self, seed: Seed, action=None, levels=LEVELS, *, exact=False):
        base = self.m
        knots = self._knots(seed, action)
        data = list(self.pool.map(lambda s: self._at(float(s), seed, action, levels, exact), knots))
        ts = seed.seconds + np.arange(HORIZON + 1, dtype=float)
        heat_knots = np.stack([v.heat_mw for v in data])
        h = np.column_stack([np.interp(ts, knots, heat_knots[:, p]) for p in range(16)])
        # Both branches inherit pre-issue commands. Beyond that instant each
        # gets its own available absorbed heat and delayed pump target.
        demand = np.stack([base.setpoint(o, seed.weather) for o in data])
        past = np.asarray(seed.clock)
        target = np.asarray(seed.setpoints)
        delayed_at = ts - seed.weather.settings["pump_delay"]
        middle = np.column_stack([np.interp(delayed_at, knots, demand[:, p]) for p in range(2)])
        early = delayed_at < ts[0]
        for p in range(2):
            middle[early, p] = np.interp(delayed_at[early], past, target[:, p])
        flow, flow_mid = pump_ramp(seed.flow, middle, 1., seed.weather.settings["up"],
                                   seed.weather.settings["down"])
        temp = advance(ts, seed.temp, flow_mid, h, base.inventory, PATH_INDEX)
        factors, valid = base.factor(temp, flow)
        label = action.label if action else "保持原镜位"
        summary = dict(label=label, feasible=False, sampled=len(ts), opticalKnots=len(knots),
                       mesh=[list(base.s.grids[i].shape) for i in levels], span=HORIZON,
                       profile="按秒推进热工，光学在计算节点间插值")
        if not valid.all():
            summary.update(state="invalid", reason=FLOW_DOMAIN)
            return Trial(label, action, ts, knots, data, temp, flow, np.empty(0), [], h.sum(axis=1),
                         False, summary)
        margins, raw, details, peaks, ratios = critical_rows(base, data, factors, ts, knots, levels)
        out = temp[:, :, -1]
        outlet_gap = SALT_OUTLET_DESIGN_C - out.max(axis=1)
        violated = (margins < -1e-8) | (outlet_gap < -1e-8)
        first = int(np.argmax(violated)) if violated.any() else HORIZON
        # Recheck potential first crossings and the limiting gap on CPU.
        # Numerical noise near any later point cannot change the first crossing
        # once the earlier sign is independently established.
        if self.projector.enabled and not exact and levels == LEVELS:
            near = ((np.abs(margins) <= 2 * GPU_MARGIN_KW) | (np.abs(outlet_gap) <= .004))
            if bool(near[:first + 1].any()) or abs(float(margins.min())) <= 2 * GPU_MARGIN_KW:
                return self.trial(seed, action, levels, exact=True)
        j = int(margins.argmin())
        summary["footprints"] = "CPU float64" if exact or not self.projector.enabled else "CUDA validated"
        lev, cell, fd, afd = details[j]
        loc = location(base.s.grids[lev], cell)
        which, branch = np.unravel_index(out.argmax(), out.shape)
        temperature = float(out[which, branch])
        violations = np.flatnonzero(violated)
        exceed = None
        if len(violations):
            i = int(violations[0])
            kind = "afd" if margins[i] < -1e-8 else "temperature"
            ql, kl, y, L = details[i]
            area = location(base.s.grids[ql], kl)["panel"] if kind == "afd" else ("W8" if out[i].argmax() == 0 else "E8")
            exceed = dict(offset=i, at=base.civil(ts[i]), panel=area, kind=kind)
        total = h.sum(axis=1)
        seconds = np.diff(ts)
        energy = float(((total[:-1] + total[1:]) * seconds * 0.5).sum() / 3600)
        summary.update(state="risk" if exceed else "hold", feasible=not len(violations),
                       minimum=float(margins[j]), rawMinimum=float(raw.min()), tightPanel=loc["panel"],
                       tightAz=float(loc["az_deg"]), tightZ=float(loc["z_m"]),
                       tightOffset=j, tightFD=fd, tightAFD=afd,
                       peakFD=float(peaks.max()), maxUtil=float(ratios.max()),
                       outletPeak=temperature, outletPanel=("W8", "E8")[branch],
                       outletOffset=int(which), first=exceed, absorbedMWh=energy,
                       atRiskSamples=int(len(violations)))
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
            yield Intervention(next_ctrl, "按计划换单", "day", next_t - 4, next_t, "基准日计划的下一张已复核镜单",
                               ch, int(np.count_nonzero(ctrl.on & ~next_ctrl.on)), len(aimed))
        s = replace(base.s, vector=seed.optics.vector, dni=seed.optics.dni)
        p = Plan(s, base.sc, ctrl.pose, ctrl.on, seed.flow, seed.temp,
                 list(hold.optics[0].q), dict(plan_id=ctrl.id))
        actions, _ = candidates(p, base.cfg)
        threshold = now + BUDGET + max(8, base.cfg["delay"])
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
                               threshold - 4, threshold, c.reason, tuple(map(int, rows)),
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
        counts = dict(screened=0, verified=0)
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
                    break
                a = self.trial(seed, action, (0,))
                counts["screened"] += 1
                if a.valid and a.summary["feasible"]:
                    trials.append(a)
            max_verified = 2
            for a in sorted(trials, key=lambda v: v.summary["absorbedMWh"], reverse=True):
                if time.perf_counter() - mark >= BUDGET * .87 or counts["verified"] >= max_verified:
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
        selected = int(np.searchsorted(trial.knots, trial.ts[offset]))
        if selected == len(trial.knots) or trial.knots[selected] != trial.ts[offset]:
            raise ValueError("画面与预测时钟不匹配")
        return trial.optics[selected]

    def preview(self, trial: Trial, offset):
        from .ground import thumbnail
        o = self.preview_optics(trial, offset)
        view = self.m.view(o, trial.temp[offset], trial.flow[offset])
        # All five weather snapshots belong to this exact forecast publication.
        # No extra solver invocations and no look-ahead to subsequent observations.
        frames = []
        for at in PREVIEWS:
            o = self.preview_optics(trial, at)
            tile = thumbnail(o.dni, o.transmission, o.clouds, o.fraction)
            frames.append(dict(tile, offset=at, simAt=self.m.civil(trial.ts[at])))
        return dict(view, groundStrip=frames)
