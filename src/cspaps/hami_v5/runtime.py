"""Always-on local monitor. UI, cases and rendering never own the sample clock."""

from __future__ import annotations

import logging
import math
import queue
import threading
import time
import uuid
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..hami import PANEL_NAMES, PATH_INDEX, SALT_INLET_C, SALT_OUTLET_DESIGN_C
from ..hami_v4.physics import advance
from ..hami_v4.spec import digest
from .events import LEAD, TRAVEL, event_times, thermal_path
from ..hami_v4.spec import HORIZON, PERIOD
from . import FORECAST_SCHEMA, FRAME_SCHEMA, NOTICE, VERSION
from .capture import Capture
from .contract import FRESH_SECONDS, FileFeed, file_frame, iso
from .execution import VirtualExecution
from .forecast import Forecast, PREVIEWS, Seed
from .journal import Journal
from .model import BASE_START, DAY_ID, MODEL_NAME, SAMPLE, DayModel

LOG = logging.getLogger("hami.v5")
INTERVAL = 1.0
FORECAST_MAX_AGE = 32.0
COMMAND_LIMIT = 16
RETAIN_SECONDS = 7 * 86400
CLOUD_MODES = ("clear", "short", "wide", "local", "break", "broken", "custom")
PUMPS = ("constant", "fast", "normal", "slow", "custom")


def branch_rows(m, optics, temp, flow, target, limit, valid):
    rows = []
    for i, route in enumerate(PATH_INDEX):
        prev = SALT_INLET_C
        panels = []
        for k, p in enumerate(route):
            subset = m.s.grids[0].panel == p
            actual = float(optics.q[0][subset].max())
            local = m.sc.check * limit[subset] - optics.q[0][subset]
            panels.append(dict(panel=PANEL_NAMES[p], inletC=prev, outletC=float(temp[i, k]),
                               absorbedMW=float(optics.heat_mw[p]), peakFD=actual,
                               minMargin=float(local.min()) if valid else None))
            prev = float(temp[i, k])
        rows.append(dict(branch="AB"[i], flow=float(flow[i]), target=float(target[i]),
                         outletC=float(temp[i, -1]), outletPanel=panels[-1]["panel"], panels=panels))
    return rows


def monitoring_frame(model, session, seq, wall, optics, temp, flow, demand, weather, moving):
    afd, valid_map = model.limit(temp, flow)
    inside = model.window(optics.seconds)
    valid = (inside and bool(valid_map.all()) and bool(np.isfinite(afd).all() and np.all(afd >= 0))
             and bool(np.isfinite(flow).all() and (flow > 0).all() and np.isfinite(temp).all()))
    q = optics.q[0]
    margin = model.sc.check * afd - q
    local = int(margin.argmin()) if valid else None
    lim = float(margin[local]) if local is not None else None
    spot = model.witness_result(optics,temp,flow) if valid and hasattr(model,"witness_result") else None
    governing = spot is not None and spot["margin"] < lim
    if governing:
        lim = spot["margin"]
    outlet = float(temp[:, -1].max())
    outside = "withdrawing" if optics.ctrl.on.any() else "standby"
    status = outside if not inside else (
        "invalid" if not valid else "risk" if lim < 0.0 or outlet > SALT_OUTLET_DESIGN_C else "tracking"
    )
    slot = optics.ctrl.slot
    change, following = model.next_control(optics.seconds)
    scenename = f"{session}-{seq:08d}"
    return dict(
        schema=FRAME_SCHEMA, source="virtual", provenance="virtual-model", model=MODEL_NAME,
        dataset="synthetic" if SAMPLE else "candidate",
        session=session, seq=seq, sampledAt=iso(wall), receivedAt=iso(time.time()),
        simAt=model.civil(optics.seconds), simSecond=optics.seconds, simDay=model.day_index(optics.seconds),
        quality="good", qualityReason=None, limits=dict(check=model.sc.check,
            solve=getattr(model.sc, "work", None), outletC=SALT_OUTLET_DESIGN_C, basis="incident"),
        metrics=dict(available=int(model.s.available.sum()) if hasattr(model.s, "available") else None,
            powerMW=float(optics.heat_mw.sum()), mirrors=int(optics.ctrl.on.sum()), margin=lim,
            outletC=outlet, dni=float(optics.dni * optics.transmission.mean()),
            shaded=int(np.count_nonzero(optics.ctrl.on & (optics.transmission < .95))),
        ),
        salt=branch_rows(model, optics, temp, flow, demand, afd, valid),
        plan=dict(day=model.day, slot=slot, mask=optics.ctrl.id, moving=moving,
                  cutoff=model.civil(model.cutoff) if hasattr(model, "cutoff") else None,
                  withdrawal=outside == "withdrawing" and not inside, leadSeconds=LEAD,
                  startsAt=(model.info["rows"][slot]["time"] if slot is not None else None),
                  nextAt=model.civil(change), nextIn=change - optics.seconds,
                  nextMask=following.id, scenario=model.sc.code, scenarioId=model.sc.id),
        current=dict(state=status, panel=spot["panel"] if governing else
                     PANEL_NAMES[model.s.grids[0].panel[local]] if local is not None else None,
                     witness=spot, governing="witness" if governing else "grid" if valid else None,
                     gridMargin=float(margin[local]) if valid else None,
                     peakFD=max(float(q.max()),spot["peak"] if spot else 0.),
                     maxUtil=max(float(np.max(q[afd > 0] / afd[afd > 0])), (spot or {}).get("ratio") or 0.)
                     if valid and (afd > 0).any() else None, afdValid=valid, grid=list(model.s.grids[0].shape),
                     rawMargin=min(float((afd - q).min()),spot["raw"] if spot else np.inf) if valid else None,
                     overReserve=int((margin < 0).sum()) + (spot["overReserve"] if spot else 0) if valid else None,
                     overRaw=int((q > afd).sum()) + (spot["overRaw"] if spot else 0) if valid else None,
                     overTemperature=bool(outlet > SALT_OUTLET_DESIGN_C) if inside else None),
        weather=dict(name=weather.settings["weather"], pump=weather.pump, clearDni=float(optics.dni)),
        scene=dict(id=scenename, layout=model.geometry()["id"], basis=MODEL_NAME),
        notice=NOTICE,
    )


class Monitor:
    """A single writer. Thread-safe read snapshots, bounded jobs and caches."""

    def __init__(self, runtime, file_path=None, day=DAY_ID, start=BASE_START, threads=3):
        self.journal = Journal(runtime / "operations.sqlite3")
        self.capture = Capture(runtime, self.journal)
        self.feed = FileFeed(file_path)
        self.day_name, self.start, self.threads = day, start, threads
        self.model, self.solver, self.execution = None, None, None
        self.clock0, self.started = time.monotonic(), time.time()
        self.physics_clock = None
        self.session = "VT-" + uuid.uuid4().hex[:10]
        self.seq = 0
        self.generation = 0
        self.invalid_reason = None
        self.last_wall = None
        self.paused = False
        self.v_status = "warming"
        self.v_reason = "正在校验日计划与镜位"
        self.f_status = self.feed.status(self.started, self.clock0)
        self.f_current = None
        self.trace, self.scenes = deque(maxlen=720), OrderedScene(maximum=10)
        self.watcher = None
        self.next_forecast = 0
        self.future, self.seed = None, None
        self.day_future = None
        self.day_selection = None
        self.forecast, self.trials = None, {}
        self.forecast_mono = None
        self.last_gap = None
        self.preview_cache = {}
        self.frame = None
        self.frame_mono = None
        self.file_actions = {}
        self.history_changed = {}
        self.metrics = Counter()
        self.cycle = deque(maxlen=900)
        self.delays = deque(maxlen=900)
        self.queue = queue.Queue(maxsize=COMMAND_LIMIT)
        self.lock = threading.RLock()
        self.shutdown = threading.Event()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hami-assessment")
        self.day_loader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hami-day-archive")
        self.thread = threading.Thread(target=self.loop, name="hami-samples", daemon=True)

    def launch(self):
        # A fresh offline install has no Numba cache. Loading the archive and
        # compiling inside ticks 0 and 1 would lose several physical seconds.
        # Do not publish, renumber or backfill any samples during preparation.
        if self.model is None:
            try:
                self.initialize()
            except (OSError, ValueError, KeyError):
                # Preserve the live file reader and the existing retry path
                # if the virtual day archive is temporarily unavailable.
                LOG.warning("Virtual model not ready at startup, retrying in monitor", exc_info=True)
        self.clock0, self.started = time.monotonic(), time.time()
        self.f_status = self.feed.status(self.started, self.clock0)
        self.thread.start()

    def close(self):
        self.shutdown.set()
        self.thread.join()
        self.executor.shutdown(wait=True, cancel_futures=True)
        self.day_loader.shutdown(wait=True, cancel_futures=True)
        if self.solver:
            self.solver.close()
        self.journal.close()

    def submit(self, data):
        if not isinstance(data, dict):
            raise ValueError("工程指令格式无效")
        done = queue.Queue(maxsize=1)
        try:
            self.queue.put_nowait((dict(data), done))
        except queue.Full as exc:
            raise ValueError("本机虚拟试验请求过多，请稍候") from exc
        try:
            value = done.get(timeout=7)
        except queue.Empty as exc:
            raise ValueError("虚拟工作线程尚未确认请求，请刷新状态") from exc
        if isinstance(value, BaseException):
            raise value
        return value

    def invalidate(self, reason="输入或镜单已更新"):
        """Atomically retire published and in-flight products, keeping evidence."""
        with self.lock:
            published = self.forecast
            in_flight = self.seed is not None and self.seed.generation == self.generation
            self.generation += 1
            self.forecast, self.trials, self.preview_cache = None, {}, {}
            self.forecast_mono = None
            self.next_forecast = 0
            self.invalid_reason = reason
            if published or in_flight:
                self.metrics["revokedForecasts"] += 1
                self.journal.notice("virtual", self.session, time.time(), "forecast_revoked", reason,
                                    self.physics_clock, forecast=(published or {}).get("id"),
                                    generation=self.generation, pending=in_flight)

    def _inputs(self, control):
        """Do not include ordinary sampling ticks in the dependency revision."""
        return digest(dict(session=self.session, day=self.model.day, plan=control.id,
                           layout=self.model.geometry()["id"], limit=self.model.sc.id,
                           check=self.model.sc.check, weather=self.weather.settings,
                           version=getattr(self.weather, "version", None), model=MODEL_NAME))

    def _gap(self, missing, seconds, wall):
        """Invalidate both pending and published advice before accepting commands."""
        if not missing:
            return
        self.metrics["missedTicks"] += missing
        self.invalidate("逐秒采样中断")
        first = seconds - missing * INTERVAL
        if self.execution is not None:
            self.execution.gap(first, seconds, wall)
        reason = f"缺少 {missing} 个逐秒采样，旧研判已撤销，热工按实际间隔近似推进"
        self.last_gap = dict(at=iso(wall), missing=missing, firstSecond=first, resumedSecond=seconds)
        self.journal.notice("virtual", self.session, wall, "sample_gap", reason, seconds,
                            missing=missing, firstSecond=first, resumedSecond=seconds)
        self._virtual_health("warming", reason, wall, seconds)

    def _command(self, data, seconds, wall):
        command = data.get("action")
        if command == "simulate-stream":
            if set(data) != {"action", "paused"} or type(data.get("paused")) is not bool:
                raise ValueError("请选择暂停或恢复本机虚拟输入")
            self.paused = data["paused"]
            self.invalidate()
            self._virtual_health("missing" if self.paused else "warming",
                                 "已模拟虚拟数据中断" if self.paused else "等待下一帧有效虚拟采样", wall, seconds)
            return dict(ok=True, paused=self.paused)
        if self.model is None or self.execution is None:
            raise ValueError("虚拟电站尚在初始化")
        if command == "activate-virtual-day":
            from .daily import path_for

            if set(data) != {"action", "id"}:
                raise ValueError("请选择一份已复核的虚拟日计划")
            identifier = data["id"]
            plan = path_for(identifier)
            if identifier == self.day_name or self.paused or self.day_future is not None:
                raise ValueError("当前计划已在使用、虚拟输入暂停或正在校验另一份计划")
            if not (plan / "schedule.sha.json").is_file() or not (plan / "schedule.zip").is_file():
                raise ValueError("这份计划尚无已封存的逐镜镜单")
            self.day_selection = dict(id=identifier, state="loading", reason="正在独立校验日计划的镜单、限值及镜位")
            self.invalidate("正在切换日计划")
            self.day_future = self.day_loader.submit(self._load_day, identifier, seconds % 86400.)
            return dict(ok=True, **self.day_selection)
        if command == "simulate-weather":
            if set(data) - {"action", "weather", "pump", "cloud", "early", "up", "down", "pump_delay"}:
                raise ValueError("未知云影参数")
            if data.get("weather") not in CLOUD_MODES or data.get("pump") not in PUMPS:
                raise ValueError("请选择有效天气和泵响应")
            if self.paused:
                raise ValueError("恢复虚拟输入后可更换工况")
            change = self.model.weather({k: v for k, v in data.items() if k != "action"}, seconds + 4,
                                        self.generation + 1)
            self.weather = change
            self.invalidate("天气或泵响应已切换")
            self.journal.notice("virtual", self.session, wall, "scenario", "切换虚拟天气与泵响应", seconds)
            return dict(ok=True, weather=change.settings, startsAt=self.model.civil(change.since))
        if command == "simulate-feedback":
            if set(data) != {"action", "fault"} or data.get("fault") not in ("none", "missing", "rejected", "mixed"):
                raise ValueError("请选择有效的虚拟反馈类型")
            self.execution.demo(seconds, wall, data["fault"], not self.paused and self.v_status == "good")
            self.invalidate()
            return dict(ok=True, id=self.execution.pending.id)
        if command == "apply-virtual-advice":
            if set(data) != {"action", "id"} or not isinstance(data.get("id"), str):
                raise ValueError("请选择有效的虚拟 APS 建议")
            identifier = data["id"]
            with self.lock:
                assessment = self.current("virtual")["assessment"]
                advice = self.trials.get(identifier, {}).get("advice")
            if (self.paused or not assessment.get("virtualExecutable") or assessment["forecastId"] != identifier
                    or advice is None or self.execution.ctrl.id != assessment["initialPlan"]
                    or self.day_future is not None or self.frame["simSecond"] != seconds
                    or assessment.get("session") != self.session or assessment.get("generation") != self.generation
                    or assessment.get("inputs") != self._inputs(self.execution.ctrl)
                    or not advice.valid or not advice.summary["feasible"]
                    or advice.intervention.control.id != assessment["option"]["plan"]
                    or advice.intervention.end - seconds < LEAD
                    or self.frame["current"]["state"] != "tracking"):
                raise ValueError("此建议已过期、镜单有变化或需要新鲜虚拟输入")
            task = self.execution.schedule_advice(advice.intervention, identifier, seconds, wall)
            if task is None:
                raise ValueError("当前虚拟镜单已经满足目标镜位")
            self.invalidate("已受理虚拟建议，禁止重放")
            return dict(ok=True, id=task.id, startsAt=self.model.civil(task.start),
                        takesEffectAt=self.model.civil(task.scheduled))
        raise ValueError("未知本机虚拟试验")

    def _commands(self, seconds, wall):
        for _ in range(4):
            try:
                data, done = self.queue.get_nowait()
            except queue.Empty:
                break
            try:
                done.put(self._command(data, seconds, wall))
            except (ValueError, TypeError) as exc:
                done.put(ValueError(str(exc)))

    def _virtual_health(self, state, reason, wall, sec):
        with self.lock:
            changed = state != self.v_status or reason != self.v_reason
            self.v_status, self.v_reason = state, reason
        if changed:
            self.journal.notice("virtual", self.session, wall, state, reason, sec)

    def _file(self, wall, mono):
        value = self.feed.poll(wall, mono)
        status = self.feed.status(wall, mono)
        token = (status["session"], status["state"], status["reason"])
        if token != self.history_changed.get("file"):
            self.history_changed["file"] = token
            self.journal.notice("file", status["session"], wall, status["state"], status["reason"])
        with self.lock:
            self.f_status, self.f_current = status, self.feed.current
        if value is None:
            return
        self.journal.sample(file_frame(value, status), wall)
        a = value.get("action")
        if a is None or value["quality"] != "good":
            return
        task = (value["session"], a["id"])
        identity = (a["kind"], a["panel"], a["count"])
        old = self.file_actions.get(task)
        if old is not None and old != identity:
            self.journal.notice("file", status["session"], wall, "invalid_action", "相同任务编号的动作元数据冲突")
            return
        if len(self.file_actions) >= 2048 and task not in self.file_actions:
            self.file_actions.pop(next(iter(self.file_actions)))
        self.file_actions[task] = identity
        self.journal.evidence(source="file", session=value["session"], batch=a["id"], stage=a["stage"],
                              segment="reported", now=wall, count=a["count"], panel=a["panel"], kind=a["kind"],
                              origin="upstream-reported", sampleAt=value["ts"], declared=value["source"],
                              detail=dict(reason="上游汇总回报，缺逐镜反馈与独立光热验证"))

    @staticmethod
    def _load_day(identifier, seconds):
        model = DayModel(identifier, seconds)
        model.geometry()
        # Use a scheduled in-service mirror list even for a night launch.
        # The all-off path skips the optical kernel and would defer its first
        # compilation to sunrise. Only local scratch values are advanced.
        slot = next((i for i, c in enumerate(model.controls) if np.any(c.on)), 0)
        optics = model.optical(float(model.switches[slot]), model.controls[slot], model.weather())
        heat = np.stack([optics.heat_mw, optics.heat_mw])
        temp = model.initial_thermal(optics)
        flow = np.stack([model.flow, model.flow]).astype(float, copy=False)
        advance(np.array([0., INTERVAL]), temp, flow, heat, model.inventory, PATH_INDEX)
        return model

    def _set_day(self, model, seconds, session):
        solver = Forecast(model, self.threads)
        execution = VirtualExecution(model, model.target(seconds), session, self.journal)
        old_solver = self.solver
        with self.lock:
            self.model, self.solver, self.execution = model, solver, execution
            self.day_name, self.session = model.day, session
            self.last_gap = None
            self.temp, self.previous = None, None
            self.weather = model.weather()
            self.flow = model.flow.copy()
            self.trace.clear()
            self.scenes.data.clear()
            self.seq, self.frame, self.frame_mono, self.physics_clock = 0, None, None, None
            self.invalidate()
        if old_solver is not None:
            old_solver.close()

    def initialize(self):
        self._set_day(self._load_day(self.day_name, self.start), self.start, self.session)

    def _activate_day(self, seconds, wall, tick):
        load = self.day_future
        if load is None or not load.done() or self.future is not None or self.execution.active() or self.paused:
            return seconds
        self.day_future = None
        try:
            model = load.result()
        except Exception:
            LOG.exception("Requested day archive failed validation")
            self.day_selection = dict(**self.day_selection, failure=True)
            self.day_selection.update(state="failed", reason="新日计划校验失败，继续使用当前镜单")
            return seconds
        local = seconds % 86400.
        session = "VT-" + uuid.uuid4().hex[:10]
        self.execution.stop_observing(wall, seconds, "切换虚拟日计划，旧会话出口状态未完成观察")
        self.journal.notice("virtual", self.session, wall, "day_switch", "结束旧虚拟会话并保留历史", seconds)
        self._set_day(model, local, session)
        self.start = local - tick * INTERVAL
        self.day_selection = dict(id=model.day, state="active", reason="新计划已开启独立虚拟会话", session=session)
        self.journal.notice("virtual", session, wall, "day_switch", "启用已复核日计划 " + model.day, local)
        return local

    def _step(self, seconds, wall, mono):
        model, weather = self.model, self.weather
        if ((self.previous is not None and seconds <= self.previous.seconds)
                or (self.last_wall is not None and wall < self.last_wall)):
            self.invalidate("采样时间倒退或重复")
            self._virtual_health("invalid", "采样时钟未单调推进", wall, seconds)
            return
        if self.frame_mono is not None and mono - self.frame_mono > FRESH_SECONDS and not self.paused:
            self.invalidate("采样失去时效")
        self.last_wall = wall
        active = self.execution.active()
        motion = self.execution.pending
        control = self.execution.tick(seconds, wall, not self.paused)
        moving = self.execution.active()
        if active != moving or (self.previous is not None and control.id != self.previous.ctrl.id and not moving):
            self.invalidate()
        optics = model.optical(seconds, control, weather)
        left_risk = False
        demand = model.setpoint(optics, weather)
        if self.previous is None:
            self.temp = model.initial_thermal(optics)
            self.trace.append((seconds - 120., tuple(self.flow)))
        else:
            prev = self.previous
            jumps = [motion.scheduled] if motion and prev.seconds < motion.scheduled <= seconds else []
            boundaries = [motion.start] if motion else []
            if motion and motion.start < seconds and motion.scheduled > prev.seconds:
                boundaries.extend(np.arange(motion.start, motion.scheduled, .5))
            ts = event_times(prev.seconds, seconds, boundaries, jumps,
                             step=1 if seconds-prev.seconds <= 30 else seconds-prev.seconds)
            light = [prev]
            for i, t in enumerate(ts[1:-1], 1):
                c = motion.state(t, before=ts[i+1] == t) if motion else prev.ctrl
                light.append(model.optical(t, c, weather))
            light.append(optics)
            heat = np.stack([o.heat_mw for o in light])
            targets = np.stack([model.setpoint(o, weather) for o in light])
            times, points = zip(*self.trace)
            fine, _, flow, temp = thermal_path(ts, heat, targets, times, points, weather.settings,
                                               self.flow, self.temp, model.inventory)
            for i, t in enumerate(ts[1:-1], 1):
                self.trace.append((t, tuple(targets[i])))
                ix = np.searchsorted(fine, t)
                limit, ok = model.limit(temp[ix], flow[ix])
                spot = model.witness_result(light[i],temp[ix],flow[ix]) if hasattr(model,"witness_result") else None
                if (not ok.all() or not np.isfinite(limit).all() or (spot and spot["margin"]<0)
                        or np.any(light[i].q[0] > model.sc.check * limit)
                        or temp[ix, :, -1].max() > SALT_OUTLET_DESIGN_C):
                    left_risk = True
            self.temp, self.flow = temp[-1], flow[-1]
        self.trace.append((seconds, tuple(demand)))
        self.previous = optics
        self.physics_clock = seconds
        if self.paused:
            return
        self.seq += 1
        frame = monitoring_frame(model, self.session, self.seq, wall, optics, self.temp, self.flow, demand, weather, moving)
        afd, _ = model.limit(self.temp, self.flow)
        valid = frame["current"]["afdValid"]
        state = frame["current"]["state"]
        if state != "tracking" or left_risk:
            reason = ("动作区间中存在未通过的光热状态" if left_risk else
                      {"risk": "当前采样越线", "invalid": "当前限值或通盐状态失效",
                       "standby": "进入计划外待机", "withdrawing": "计划外仍有在投"}[state])
            if left_risk:
                frame["current"]["intervalRisk"] = True
                self.journal.notice("virtual", self.session, wall, "interval_risk", reason, seconds)
            if self.invalid_reason != reason or self.forecast or self.trials or self.preview_cache:
                self.invalidate(reason)
        elif self.forecast and self.forecast.get("inputs") not in (None, self._inputs(control)):
            self.invalidate("输入版本已变更")
        self.execution.check(optics, afd, valid, self.temp, wall, True, witness=frame["current"]["witness"])
        self.capture.stage(model, frame, optics, afd if valid else np.full_like(afd, np.nan), self.temp, self.flow, valid)
        with self.lock:
            self.frame = frame
            self.frame_mono = mono
            self.scenes.put(frame["scene"]["id"], (frame, optics, self.temp, self.flow))
        self.journal.sample(frame, wall)
        self._virtual_health("good", None, wall, seconds)
        if (self.future is None and not moving and state == "tracking" and not left_risk
                and self.day_future is None and seconds >= self.next_forecast):
            history = list(self.trace)
            times, points = zip(*history)
            issue = Seed(seconds, optics, self.temp, self.flow, times, points, weather,
                         self.session, self.seq, wall, self.generation)
            self.seed = issue
            self.seed_inputs = self._inputs(control)
            self.future = self.executor.submit(self.solver.run, issue)
            self.next_forecast = seconds + PERIOD
            self.metrics["issuedForecasts"] += 1

    def _publish_forecast(self, wall, mono):
        future = self.future
        if future is None or not future.done():
            return
        self.future = None
        seed, self.seed = self.seed, None
        try:
            outcome = future.result()
        except Exception:
            self.metrics["forecastErrors"] += 1
            LOG.exception("Forecast failed")
            outcome = dict(state="invalid", reason="本轮数值预测失败，等待下一轮", previews={})
        if (seed.generation != self.generation or self.paused or self.previous is None
                or seed.session != self.session or seed.optics.ctrl.id != self.previous.ctrl.id
                or self.seed_inputs != self._inputs(self.previous.ctrl)
                or not self.frame or self.frame["current"]["state"] != "tracking"
                or self._virtual_quality()[0] != "good" or self.execution.active()):
            self.metrics["discardedForecasts"] += 1
            return
        trials = outcome.pop("previews")
        leads = dict(issueSecond=seed.seconds, issueSimAt=self.model.civil(seed.seconds),
                     endSimAt=self.model.civil(seed.seconds + HORIZON),
                     pump=dict(delay=seed.weather.settings["pump_delay"], up=seed.weather.settings["up"],
                               down=seed.weather.settings["down"], mode=seed.weather.pump),
                     horizon=HORIZON, cycle=PERIOD, publishedOffset=max(0.0, wall - seed.issued))
        option = outcome.get("option")
        if wall - seed.issued > PERIOD or wall < seed.issued:
            outcome.update(state="invalid", reason="本轮预测发布超时，等待新观测", option=None)
            trials = {}
            self.metrics["lateForecasts"] += 1
        elif option is not None and option["origin"] == "aps" and (
                option["startOffset"] - (wall - seed.issued) < 2
                or option["effectiveOffset"] - (wall - seed.issued) < LEAD):
            outcome.update(state="insufficient", reason="计算结束时已错过建议开始时刻", option=None)
            trials.pop("advice", None)
        hold = trials.get("hold")
        if hold is not None and hold.valid:
            offsets = np.arange(0, HORIZON + 1, 5)
            indices = hold.sample(offsets)
            leads["trend"] = dict(
                offsets=offsets.tolist(),
                outletC=hold.temp[indices, :, -1].round(4).tolist(),
                flow=hold.flow[indices].round(4).tolist(),
                powerMW=hold.total_mw[indices].round(4).tolist(),
                margin=hold.cold[indices].round(4).tolist())
        data = dict(schema=FORECAST_SCHEMA, id=f"{self.session}-F{seed.seq:08d}", session=self.session,
                    source="virtual", provenance="model-prediction", sourceSeq=seed.seq,
                    issuedAt=iso(seed.issued), publishedAt=iso(wall), **leads, **outcome,
                    generation=seed.generation, inputs=self.seed_inputs,
                    validUntil=iso(seed.issued + FORECAST_MAX_AGE),
                    initialPlan=seed.optics.ctrl.id, weather=seed.weather.settings["weather"],
                    previewOffsets=list(PREVIEWS) if any(t.valid for t in trials.values()) else [],
                    branches=[name for name, t in trials.items() if t.valid])
        with self.lock:
            self.forecast, self.forecast_mono = data, mono
            self.trials = {data["id"]: trials}
            self.preview_cache = {}
        self.journal.forecast(data, wall)
        self.metrics["publishedForecasts"] += 1
        if data.get("elapsed") is not None:
            self.delays.append(float(data["elapsed"]))
        if data.get("option") and data["option"]["origin"] == "aps":
            option = data["option"]
            self.journal.evidence(source="virtual", session=self.session, batch=data["id"], stage="suggested",
                                  segment="advisory", now=wall, count=len(option["indices"]), mirrors=option["indices"],
                                  simSecond=seed.seconds, simAt=self.model.civil(seed.seconds), kind="advisory",
                                  origin="aps-recommendation", panel=data["hold"].get("tightPanel"),
                                  detail=dict(reason=data["reason"], effectiveOffset=option["effectiveOffset"]))

    def loop(self):
        tick = 0
        pruned = 0.
        init_retry = 0
        while not self.shutdown.is_set():
            next_due = self.clock0 + tick * INTERVAL
            if self.shutdown.wait(max(next_due - time.monotonic(), 0.)):
                break
            mono, wall = time.monotonic(), time.time()
            mark = mono
            # Skip obsolete ticks after a stall. The thermal step advances
            # over the actual elapsed simulation time, never duplicates a tick.
            now_tick = max(tick, math.floor((mono - self.clock0) / INTERVAL))
            missing = now_tick - tick
            tick = now_tick + 1
            seconds = self.start + now_tick * INTERVAL
            try:
                self._gap(missing, seconds, wall)
                self._file(wall, mono)
                if self.model is None and mono >= init_retry:
                    try:
                        self.initialize()
                    except (OSError, ValueError, KeyError):
                        init_retry = mono + 10
                        self._virtual_health("invalid", "缺少或无法校验日计划与镜位。请安装本地工程包，或用 --synthetic 启动合成示例", wall, seconds)
                        LOG.exception("Opening V4 reference failed")
                if self.model is not None:
                    seconds = self._activate_day(seconds, wall, now_tick)
                    self._step(seconds, wall, mono)
                    self._publish_forecast(time.time(), time.monotonic())
                # Validate commands against this tick, never the preceding
                # (possibly healthy) frame. Failed sampling never accepts one.
                self._commands(seconds, time.time())
                if mono - pruned > 3600:
                    self.journal.prune(wall - RETAIN_SECONDS)
                    pruned = mono
                self.cycle.append(time.monotonic() - mark)
                self.metrics["ticks"] += 1
            except Exception:
                self.metrics["tickErrors"] += 1
                self.invalidate()
                self._virtual_health("invalid", "虚拟模型当前采样异常，等待下一帧", wall, seconds)
                LOG.exception("Monitor sample failed")

    def status(self):
        with self.lock:
            samples = tuple(self.cycle)
            forecasts = tuple(self.delays)
            return dict(
                version=VERSION, startedAt=iso(self.started), uptime=max(0., time.monotonic() - self.clock0),
                virtual=dict(session=self.session, seq=self.seq, state=self._virtual_quality()[0], paused=self.paused,
                             day=self.day_name, simSecond=self.physics_clock, selection=self.day_selection,
                             lastGap=self.last_gap),
                dataset="synthetic" if SAMPLE else "candidate", file=dict(self.f_status), counters=dict(self.metrics), notice=NOTICE,
                sampleP95=(float(np.percentile(samples, 95)) if samples else None),
                sampleMax=max(samples, default=None),
                forecastP95=(float(np.percentile(forecasts, 95)) if forecasts else None),
                forecastMax=max(forecasts, default=None),
                optics=dict(cuda=bool(self.solver and self.solver.projector.enabled),
                            devices=len(self.solver.projector.usable) if self.solver else 0,
                            maxVerifiedErrorKw=self.solver.projector.max_error if self.solver else None),
            )

    def _virtual_quality(self):
        age = time.monotonic() - self.frame_mono if self.frame_mono is not None else None
        state, reason = self.v_status, self.v_reason
        if state == "good" and age is not None and age > FRESH_SECONDS:
            state, reason = "stale", "虚拟采样已超过 5 秒"
        return state, reason, age

    def current(self, source):
        if source == "file":
            with self.lock:
                status = dict(self.f_status)
                val = self.f_current
            if val and status["state"] == "good":
                status["age"] = max(time.time() - val["sampleEpoch"], time.monotonic() - val["receivedMono"], 0)
                if status["age"] > FRESH_SECONDS:
                    status.update(state="stale", reason="外部采样已超过 5 秒")
            return file_frame(val, status)
        with self.lock:
            state, reason, age = self._virtual_quality()
            value = dict(self.frame or dict(schema=FRAME_SCHEMA, source="virtual", provenance="virtual-model",
                                           session=self.session, seq=None, metrics={}, salt=[], plan=None, scene=None,
                                           sampledAt=None, simAt=None, simSecond=None, notice=NOTICE))
            # A day switch clears the published frame before the first sample
            # of the new session.  The HTTP reader can arrive in that small
            # interval, so optional nested values must remain optional here.
            plan = value.get("plan") or {}
            current_state = (value.get("current") or {}).get("state")
            published = self.forecast
            forecast_age = None if self.forecast_mono is None else time.monotonic() - self.forecast_mono
            value.update(quality=state, qualityReason=reason, age=age, lastGap=self.last_gap)
            if (published and (state != "good" or current_state in ("risk", "standby", "invalid", "withdrawing")
                    or forecast_age is None or forecast_age > FORECAST_MAX_AGE
                    or published.get("session", self.session) != self.session
                    or published.get("generation", self.generation) != self.generation
                    or (published.get("inputs") and (not self.execution or
                         published["inputs"] != self._inputs(self.execution.ctrl)))
                    or (value.get("simSecond") is not None and published.get("issueSecond") is not None
                        and value["simSecond"] - published["issueSecond"] + (age or 0) > FORECAST_MAX_AGE))):
                self.invalidate(reason or "旧预测失效，等待新一轮有效采样")
                published = forecast_age = None
            if state != "good":
                value.update(metrics={}, salt=[], scene=None, plan=None, current=None)
                assessment = dict(state="invalid", reason=reason, forecastId=None)
            elif current_state == "risk":
                assessment = dict(state="current-risk", reason="当前采样已越线，上一轮预测已撤销", forecastId=None)
            elif current_state == "withdrawing":
                assessment = dict(state="invalid", reason="计划外仍有在投，核对撤出状态与逐镜回执", forecastId=None)
            elif current_state == "standby":
                assessment = dict(state="standby", reason="当前处于日计划外，保留采样，暂停 AFD 与调镜研判", forecastId=None)
            elif current_state == "invalid":
                assessment = dict(state="invalid", reason="当前状态超出模拟 AFD 有效域，等待恢复", forecastId=None)
            elif forecast_age is None or forecast_age > FORECAST_MAX_AGE:
                if plan.get("moving"):
                    missing_reason = "虚拟镜组正在换单，等姿态到位后重新预测"
                else:
                    missing_reason = "等待本轮有效预测" if forecast_age is None else "最近预测已过期"
                assessment = dict(state="invalid", reason=missing_reason, forecastId=None)
            else:
                assessment = dict(**published, forecastId=published["id"], age=forecast_age)
                option = published.get("option")
                if option is not None and option["origin"] == "aps":
                    elapsed = max(0., value["simSecond"] - published["issueSecond"] + (age or 0.))
                    time_left = min(option["startOffset"] - 2.,
                                    option.get("effectiveOffset", option["startOffset"] + TRAVEL) - LEAD) - elapsed
                    # A timely request needs two seconds for virtual receipt
                    # and start. The writer checks the time again on arrival.
                    assessment.update(virtualExecutable=(not self.paused and not plan.get("moving", False)
                                                          and time_left >= 0. and current_state == "tracking"),
                                      latestRequest=published["issueSecond"] + elapsed + time_left,
                                      commandWindow=max(0., time_left))
                    if time_left < 0:
                        assessment.update(state="expired", virtualExecutable=False, forecastId=None, option=None,
                                          reason="上一轮建议的起动时刻已过，等待新一轮虚拟预测")
            value["assessment"] = assessment
            return value

    def scene(self, frame_id):
        with self.lock:
            if self._virtual_quality()[0] != "good":
                raise ValueError("当前数据不新鲜，停止更新三维光热画面")
            frame, optics, temp, flow = self.scenes.get(frame_id)
            model = self.model
        scene = model.view(optics, temp, flow)
        return dict(**scene, id=frame["scene"]["id"], layout=frame["scene"]["layout"], seq=frame["seq"],
                    sampledAt=frame["sampledAt"], simAt=frame["simAt"], kind="current", plan=optics.ctrl.id)

    def preview(self, forecast_id, branch, offset):
        key = (forecast_id, branch, offset)
        with self.lock:
            state = self.current("virtual")["assessment"]
            trials = self.trials.get(forecast_id, {})
            if state["forecastId"] != forecast_id or branch not in trials or offset not in PREVIEWS:
                raise ValueError("预测已换轮或缺少这一分支")
            cached = self.preview_cache.get(key)
            if cached is not None:
                return cached
            trial = trials[branch]
            solver = self.solver
        raw = solver.preview(trial, offset)
        idx = trial.sample(offset)
        raw.update(id=f"{forecast_id}/{branch}/{offset}", kind="forecast", forecastId=forecast_id,
                   layout=solver.m.geometry()["id"], branch=branch, offset=offset,
                   issuedAt=state["issuedAt"], simAt=solver.m.civil(trial.ts[idx]),
                   forecast=dict(powerMW=float(trial.total_mw[idx]),
                                 margin=float(trial.cold[idx]),
                                 outletC=float(trial.temp[idx, :, -1].max()), flow=trial.flow[idx].tolist()))
        with self.lock:
            if (self.current("virtual")["assessment"].get("forecastId") != forecast_id
                    or self.trials.get(forecast_id, {}).get(branch) is not trial):
                raise ValueError("预测已撤销或切换会话")
            self.preview_cache[key] = raw
        return raw


class OrderedScene:
    def __init__(self, maximum):
        self.max = maximum
        self.data = {}

    def put(self, k, v):
        self.data[k] = v
        if len(self.data) > self.max:
            del self.data[next(iter(self.data))]

    def get(self, key):
        try:
            return self.data[key]
        except KeyError as exc:
            raise ValueError("采样画面已换帧") from exc
