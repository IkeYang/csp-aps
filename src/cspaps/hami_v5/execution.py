"""Virtual actuator feedback. There is no connection to equipment or command API."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..hami import PANEL_NAMES, SALT_OUTLET_DESIGN_C
from . import NOTICE
from .model import Control
from .events import LEAD, TRAVEL, trajectory


@dataclass
class Motion:
    id: str
    source_ctrl: Control
    desired: Control
    effective: Control
    scheduled: float
    start: float
    requested: float
    reason: str
    kind: str
    wanted: np.ndarray
    acked: np.ndarray
    reached: np.ndarray
    missing: np.ndarray
    rejected: np.ndarray
    stamps: set = field(default_factory=set)
    lost: set = field(default_factory=set)
    effect_at: float | None = None
    thermal_ok_since: float | None = None
    thermal_last: float | None = None

    def state(self, seconds, *, before=False):
        return trajectory(self.source_ctrl, self.effective, self.start, self.scheduled,
                          seconds, before=before)


class VirtualExecution:
    def __init__(self, model, initial, session, journal):
        self.m, self.ctrl, self.session, self.journal = model, initial, session, journal
        self.pending = None
        self.last_target = initial.slot
        self.sequence = 0
        self.waiting = deque(maxlen=8)
        self.fault = "none"

    def active(self):
        return self.pending is not None

    def _event(self, task, stage, ids, now, sim, available, **detail):
        if stage in task.stamps or stage in task.lost or not len(ids):
            return False
        segment = "virtual"
        if not available:
            # The actuator continues to move during a telemetry gap. Never
            # backfill an acknowledgement or pose using a later observation.
            task.lost.add(stage)
            segment = "missing-" + stage
            detail = dict(expected=stage, reason="数据中断，该阶段无独立反馈，恢复后不补记成功")
            stage = "unobserved"
        else:
            task.stamps.add(stage)
        names = [PANEL_NAMES[i] for i in sorted(set(self.m.s.sector[ids]))]
        return self.journal.evidence(source="virtual", session=self.session, batch=task.id, stage=stage,
                              segment=segment, now=now, count=len(ids), mirrors=list(map(int, ids)),
                              simSecond=sim, simAt=self.m.civil(sim), panel=" · ".join(names),
                              kind=task.kind, origin="virtual-feedback", detail=detail or None,
                              provenance=NOTICE, targetPlan=task.desired.id,
                              previousPlan=task.source_ctrl.id)

    def gap(self, first, end, wall):
        """Mark phases scheduled in the half-open interval with no observation."""
        task = self.pending
        if task:
            for at, stage, ids in (
                (task.requested+1, "ack", task.acked), (task.requested+2, "rejected", task.rejected),
                (task.start, "moving", task.reached), (task.scheduled, "missing", task.missing),
                (task.scheduled, "position", task.reached),
            ):
                if first <= at < end:
                    self._event(task, stage, ids, wall, at, False)
        for item in self.waiting:
            item.thermal_last = None

    def stop_observing(self, wall, seconds, reason):
        for task in self.waiting:
            self._event(task, "observation_stopped", task.reached, wall, seconds, True, reason=reason)
        self.waiting.clear()

    def _start(self, target, seconds, when, wall, reason, kind, available, *, identifier=None, starts=None):
        current = self.ctrl
        changed = (target.on != current.on) | (target.on & current.on & np.any(target.pose != current.pose, axis=1))
        wanted = np.flatnonzero(changed)
        if not len(wanted):
            if seconds >= when:
                self.ctrl = target
                self.last_target = target.slot
            return None
        self.last_target = target.slot
        # Known fault groups preserve the previous verified state. Their
        # missing effects are never invented when the timer expires.
        gone = np.empty(0, dtype=int)
        reject = np.empty(0, dtype=int)
        if self.fault in ("missing", "mixed"):
            gone = wanted[:min(2, len(wanted))]
        if self.fault in ("rejected", "mixed"):
            reject = wanted[len(gone):len(gone) + 1]
        ack = np.setdiff1d(wanted, gone, assume_unique=True)
        reached = np.setdiff1d(ack, reject, assume_unique=True)
        pose, on = current.pose.copy(), current.on.copy()
        pose[reached], on[reached] = target.pose[reached], target.on[reached]
        effective = Control.new(pose, on, target.slot)
        self.sequence += 1
        self.pending = task = Motion(
            identifier or f"{self.session}-A{self.sequence:04d}", current, target, effective, when,
            max(seconds + 2, when - TRAVEL) if starts is None else starts,
            seconds, reason, kind, wanted, ack, reached, gone, reject,
        )
        change = [[int(i), bool(current.on[i]), *map(float, current.pose[i]), bool(target.on[i]),
                   *map(float, target.pose[i])] for i in wanted]
        snapshot = self.m.s
        field = getattr(getattr(snapshot,"model",None),"field",None)
        ids = getattr(field,"ids",None)
        evidence = dict(schema="virtual-motion/1",day=getattr(self.m,"day",None),
                        inputId=getattr(snapshot,"signature",None),scenario=getattr(getattr(self.m,"sc",None),"id",None),
                        scheduled=when,requested=seconds,start=task.start,actualPlan=effective.id,
                        mirrorIds=[str(ids[i]) for i in wanted] if ids is not None else None,
                        kks=[str(snapshot.kks[i]) for i in wanted] if hasattr(snapshot, "kks") else None)
        self._event(task, "request", wanted, wall, seconds, available, reason=reason, version=evidence,
                    startsAt=self.m.civil(task.start), expectedEffectAt=self.m.civil(when),
                    forecast=identifier, changes=change)
        self.fault = "none"
        return task

    def schedule_advice(self, intervention, identifier, seconds, wall):
        if (self.pending is not None or not self.m.window(seconds)
                or intervention.origin != "aps" or intervention.start - seconds < 2
                or intervention.end <= intervention.start or intervention.end - seconds < LEAD
                or not self.m.window(intervention.end)):
            raise ValueError("本轮动作已来不及发起或已有镜组在运行，请等待新预测")
        kind = "joint" if intervention.aim and intervention.off else ("aim" if intervention.aim else "off")
        return self._start(intervention.control, seconds, intervention.end, wall,
                           "仅在虚拟场站试执行本轮建议。" + intervention.reason, kind, True,
                           identifier=identifier, starts=intervention.start)

    def demo(self, seconds, wall, fault, available):
        if self.pending is not None:
            raise ValueError("已有虚拟镜组在换单，待本批到位后再试")
        if not available or not self.m.window(seconds):
            raise ValueError("反馈试验需要虚拟数据在线且处于日计划内")
        use = np.flatnonzero(self.ctrl.on & (self.m.s.sector == 0))[:12]
        if len(use) < 4:
            raise ValueError("E1 在投镜不足以开展反馈试验")
        self.fault = fault
        on = self.ctrl.on.copy()
        on[use] = False
        self._start(Control.new(self.ctrl.pose, on, self.ctrl.slot), seconds, seconds + 8, wall,
                    "内容仅用于验证本机虚拟撤镜的反馈链，等待下一次日计划恢复", "off", available)

    def tick(self, seconds, wall, available):
        task = self.pending
        if task is not None and task.desired.slot is None and seconds < task.scheduled:
            # A label can advance during shutdown preparation, without
            # altering the in-flight motion, pose or illuminated set.
            slot = self.m.target(seconds)
            if slot.id == task.source_ctrl.id and slot.slot != task.source_ctrl.slot:
                self.ctrl = task.source_ctrl = slot
        if task is None:
            now_plan = self.m.target(seconds)
            if now_plan.slot != self.last_target:
                if now_plan.id == self.ctrl.id:
                    self.ctrl, self.last_target = now_plan, now_plan.slot
                else:
                    self._start(now_plan, seconds, seconds + LEAD, wall, "日计划换单 · 延迟开始", "day", available)
            if self.pending is None:
                effective_at, next_plan = self.m.next_control(seconds)
                if 0 < effective_at - seconds <= LEAD and next_plan.slot != self.last_target:
                    when = max(effective_at, seconds + LEAD)
                    reason = "日末提前撤出" if next_plan.slot is None else "日计划换单"
                    if when > effective_at:
                        reason += " · 提前量不足，按实际到位复核"
                    self._start(next_plan, seconds, when, wall, reason, "day", available)
            task = self.pending
        if task is None:
            return self.ctrl
        if seconds >= task.requested + 1:
            self._event(task, "ack", task.acked, wall, seconds, available)
        if seconds >= task.requested + 2:
            self._event(task, "rejected", task.rejected, wall, seconds, available, reason="虚拟设备拒动")
        if seconds >= task.start and seconds < task.scheduled:
            self._event(task, "moving", task.reached, wall, seconds, available)
        if seconds >= task.scheduled:
            self._event(task, "missing", task.missing, wall, seconds, available, reason="未收到虚拟回执")
            self._event(task, "position", task.reached, wall, seconds, available,
                        reason="虚拟姿态达到目标。光热复核单独记录")
            self.ctrl = task.effective
            self.waiting.append(task)
            self.pending = None
            return self.ctrl
        return task.state(seconds)

    def check(self, optical, afd, valid, temp, wall, available, *, witness=None):
        for task in tuple(self.waiting):
            t = optical.seconds
            if not available:
                task.thermal_last = None
                continue
            if "position" not in task.stamps:
                self.waiting.remove(task)
                continue
            if t - task.scheduled < 2:
                continue
            if not valid:
                self._event(task, "observation_stopped", task.reached, wall, t, True,
                            reason="超出稳定运行窗口或限值失效，光热与出口未评估")
                self.waiting.remove(task)
                continue
            same = optical.ctrl.id == task.effective.id
            matched = (optical.ctrl.on[task.reached] == task.desired.on[task.reached]) & np.all(
                optical.ctrl.pose[task.reached] == task.desired.pose[task.reached], axis=1)
            margin = float((self.m.sc.check * afd - optical.q[0]).min()) if valid else None
            if witness is not None and valid:
                margin = min(margin,witness["margin"])
            thermal_ok = (same and valid and matched.all() and margin is not None and margin >= 0
                          and np.isfinite(temp).all() and temp[:, -1].max() <= SALT_OUTLET_DESIGN_C)
            if task.effect_at is None and "effect_failed" not in task.stamps and "effect_verified" not in task.stamps:
                if thermal_ok and available and "position" in task.stamps:
                    if self._event(task, "effect_verified", task.reached, wall, t, available, minimum=margin,
                                   grid=list(self.m.s.grids[0].shape), outletC=temp[:, -1].tolist(),
                                   reason="基于已到位的虚拟姿态重新叠加全场 16 屏并核对两路出口"):
                        task.effect_at = t
                elif "position" in task.stamps:
                    self._event(task, "effect_failed", task.reached, wall, t, available, minimum=margin,
                                reason="姿态、运行网格或盐路约束尚未通过独立复核")
            if task.effect_at is not None:
                if thermal_ok and available:
                    if task.thermal_last is None or t - task.thermal_last > 1.1:
                        task.thermal_ok_since = t
                    task.thermal_last = t
                    if t - task.thermal_ok_since >= 30:
                        self._event(task, "salt_recovered", task.reached, wall, t, available,
                                    outletC=temp[:, -1].tolist(),
                                    reason="到位复核后连续采样 30 秒，两路出口保持在模拟筛查线内")
                        self.waiting.remove(task)
                        continue
                else:
                    task.thermal_last = None
            if t - task.scheduled > 120 or not same or "effect_failed" in task.stamps:
                if "effect_failed" not in task.stamps:
                    self._event(task, "observation_stopped", task.reached, wall, t, True,
                                reason="镜单已变更或观察超时，未取得连续 30 秒出口复核证据")
                self.waiting.remove(task)
