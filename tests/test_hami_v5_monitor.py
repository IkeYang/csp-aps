"""Continuity and evidence across the live operator's data boundary."""
from __future__ import annotations

import json
import time
from concurrent.futures import Future
from types import SimpleNamespace as NS

import numpy as np
import pytest

from cspaps.hami_v5.contract import FileFeed, file_frame, iso
from cspaps.hami_v5.execution import VirtualExecution
from cspaps.hami_v5.journal import Journal
from cspaps.hami_v5.model import Control, DayModel, delayed_target
from cspaps.hami_v5 import runtime as runtime_module
from cspaps.hami_v5.runtime import Monitor


@pytest.fixture
def monitor(tmp_path):
    m = Monitor(tmp_path)
    yield m
    m.executor.shutdown(wait=True, cancel_futures=True)
    m.day_loader.shutdown(wait=True, cancel_futures=True)
    m.journal.close()


def rig(m, fault="none"):
    ctrl = Control.new(np.zeros((12, 2)), np.ones(12, dtype=bool), 0)
    model = NS(s=NS(sector=np.zeros(12, dtype=int), grids=[NS(shape=(1, 16))]),
               window=lambda sec: True, civil=str, target=lambda sec: ctrl,
               next_control=lambda sec: (3600., ctrl), sc=NS(check=.95))
    e = m.execution = VirtualExecution(model, ctrl, m.session, m.journal)
    e.demo(0., 0., fault, True)
    return e


def test_sampling_clock_starts_when_monitor_worker_launches(monitor, monkeypatch):
    m = monitor
    started = []
    monkeypatch.setattr(runtime_module.time, "monotonic", lambda: 100.0 if started else 95.)
    monkeypatch.setattr(runtime_module.time, "time", lambda: 2000.0 if started else 1995.)
    monkeypatch.setattr(m, "initialize", lambda: started.append("warm"))
    monkeypatch.setattr(m.thread, "start", lambda: started.append("worker"))

    m.launch()

    assert started == ["warm", "worker"]
    assert m.clock0 == 100.0 and m.started == 2000.0
    assert m.f_status["state"] == "unavailable"


def test_preparation_does_not_consume_the_requested_night_sample(monitor, monkeypatch):
    m = monitor
    m.start = 86398
    monkeypatch.setattr(m.thread, "start", lambda: None)
    calls = []
    initial = DayModel.optical
    def observe(self, seconds, control, *args, **kwargs):
        calls.append((seconds, int(control.on.sum())))
        return initial(self, seconds, control, *args, **kwargs)
    monkeypatch.setattr(DayModel, "optical", observe)
    monkeypatch.setenv("HAMI_V5_GPU_OPTICS", "off")
    try:
        m.launch()
        assert len(calls) == 1 and calls[0][1] > 0
        assert m.seq == 0 and m.frame is m.physics_clock is m.previous is None
        assert m.model.start == 86398 and not m.model.target(m.start).on.any()
        assert not m.trace and not m.metrics and not m.last_gap
        assert not m.journal.history("virtual", m.session, 10)
        m.next_forecast = 86405
        m._step(m.start, m.started, m.clock0)
        m._step(m.start + 1, m.started + 1, m.clock0 + 1)
        assert calls[-2:] == [(86398, 0), (86399, 0)]
        assert m.seq == 2 and m.frame["current"]["state"] == "standby"
        assert m.frame["simSecond"] == 86399
        assert m.frame["metrics"]["dni"] == m.frame["metrics"]["powerMW"] == 0
        assert m.frame["current"]["afdValid"] is False
    finally:
        if m.solver:
            m.solver.close()


def test_missing_virtual_archive_does_not_prevent_file_worker_start(monitor, monkeypatch):
    started = []
    def missing():
        raise FileNotFoundError("unavailable day archive")
    monkeypatch.setattr(monitor, "initialize", missing)
    monkeypatch.setattr(monitor.thread, "start", lambda: started.append(True))
    monitor.launch()
    assert started == [True] and monitor.model is None
    assert not monitor.metrics and not monitor.last_gap


def step(e, t, available=True, offset=0.):
    ctrl = e.tick(t, t, available)
    o = NS(seconds=t, ctrl=ctrl, q=[np.ones(16)*200+offset])
    e.check(o, np.ones(16)*1000, True, np.ones((2,8))*530, t, available)
    return e.journal.batches("virtual", e.session)[0]


def test_action_is_closed_only_after_full_thermal_observation(monitor):
    e = rig(monitor)
    a = step(e, 1)
    assert a["counts"] == {"ack":12, "request":12} and not a["complete"]
    assert step(e,4)["state"] == "moving"
    assert step(e,8)["state"] == "position"
    for t in range(10,40):
        a = step(e,t)
        assert not a["complete"] and a["state"] == "effects-verified"
    a = step(e,40)
    assert a["complete"] and a["counts"]["salt_recovered"] == 12


@pytest.mark.parametrize("lost,stage", [(1,"ack"), (8,"position")])
def test_lost_feedback_cannot_reappear_on_recovery(monitor, lost, stage):
    e = rig(monitor)
    for t in range(1,45):
        a = step(e,t,t != lost)
    assert not a["complete"] and a["state"] == "exception"
    assert a["counts"]["unobserved"] == 12
    assert stage not in a["counts"]
    if stage == "position":
        assert not {"salt_recovered", "effect_verified"}.intersection(a["counts"])


def test_missing_thermal_sample_starts_a_new_observation(monitor):
    e=rig(monitor)
    for t in range(1,48):
        assert not step(e,t,t!=17)["complete"]
    assert step(e,48)["complete"]


def test_bad_effect_and_rejected_group_stay_open(monitor):
    e=rig(monitor, "mixed")
    for t in range(1,48):
        a=step(e,t,offset=999.)
    assert not a["complete"] and a["state"]=="exception"
    assert {k:a["counts"][k] for k in ("request","ack","missing","rejected","position","effect_failed")} == {
        "request":12,"ack":10,"missing":2,"rejected":1,"position":9,"effect_failed":9}


def test_gap_cancels_advice_and_phase_evidence(monitor):
    m=monitor
    e=rig(m)
    m.forecast={"id":"old"}
    m.trials={"old":object()}
    m.forecast_mono=time.monotonic()
    m.v_status="good"
    m.future=Future()
    m.future.set_result({"previews":{}})
    m.seed=NS(generation=m.generation)
    m._gap(2,3,3)
    assert m.current("virtual")["assessment"]["forecastId"] is None and not m.trials
    m._publish_forecast(3.,3.)
    assert m.metrics["discardedForecasts"]==1 and m.metrics["missedTicks"]==2
    events=m.journal.log("virtual",m.session)
    assert any(v.get("missing")==2 and v["firstSecond"]==1 and v["resumedSecond"]==3 for v in events)
    for t in range(3,45):
        a=step(e,t)
    assert not a["complete"] and "ack" not in a["counts"]


def test_interrupted_salt_observation_does_not_count_as_complete(monitor):
    e=rig(monitor)
    for t in range(1,20):
        step(e,t)
    e.stop_observing(20,20,"day switch")
    a=step(e,41)
    assert not a["complete"] and a["counts"]["observation_stopped"]==12


def test_unsafe_or_standby_sample_supersedes_preceding_good_forecast(monitor):
    m=monitor
    m.forecast=dict(id="old", state="hold")
    m.v_status="good"
    m.frame_mono=m.forecast_mono=time.monotonic()
    for current, expected in (("risk","current-risk"), ("standby","standby"), ("invalid","invalid")):
        m.frame=dict(current=dict(state=current))
        a=m.current("virtual")["assessment"]
        assert a["state"]==expected and a["forecastId"] is None
        m.frame = dict(current=dict(state="tracking"))
        assert m.current("virtual")["assessment"]["forecastId"] is None
        assert m.forecast is None
    m.frame_mono -= 10
    assert m.current("virtual")["quality"]=="stale"


def test_same_batch_name_across_sources_is_not_merged(monitor,tmp_path):
    p=tmp_path/"feed.json"
    m=monitor
    m.feed=FileFeed(p)
    now=time.time()
    for i,kind in enumerate(("test","field")):
        for j,state in enumerate(("requested","ack","position","verified")):
            t=now+i*10+j
            p.write_text(json.dumps(dict(source=kind,ts=iso(t),quality="good",powerMW=240.,mirrors=12000,
                  aFlow=426.,bFlow=421.,aTemp=500.,bTemp=460.,
                  action=dict(id="A1",kind="off",panel="E1",count=12,state=state))))
            m._file(t,1.+t)
    groups=m.journal.batches("file")
    assert len(groups)==2 and groups[0]["session"]!=groups[1]["session"]
    assert all(not x["complete"] and x["state"]=="effect-report" for x in groups)
    assert all(len(x["events"])==4 for x in groups)
    assert m.current("file")["assessment"]["state"]=="invalid"


def test_fractional_delay_and_first_command():
    history=[(-120.,(450,450)),(0.,(450,450)),(1.,(420,350)),(2.,(400,300))]
    for t in (0.,1.,2.):
        for d in (0.,0.5,1.,2.,300.):
            expect=[np.interp(t-d,[s for s,p in history],[p[i] for s,p in history]) for i in (0,1)]
            np.testing.assert_allclose(delayed_target(history,t,d),expect)


def test_wraparound_of_template_day_and_last_second():
    model=object.__new__(DayModel)
    model.switches=np.array([100.,200.,300.])
    model.controls=("a","b","c")
    model.standby="off"
    for d in (0,86400,86400*42):
        assert model.target(d+99)=="off" and model.target(d+100)=="a"
        assert model.next_control(d+300)==(d+301,"off")
        assert model.next_control(d+86399)==(d+86500,"a")
        assert model.day_index(d+86400)==d//86400+2


def test_window_uses_json_safe_bool_at_night_and_across_midnight():
    model=object.__new__(DayModel)
    model.switches=np.array([100.,200.,300.])
    model.controls=("a","b","c")
    model.standby="off"
    samples=(0.,99.,100.,300.,301.,86399.,86400.,86499.,86500.,86700.,86701.)
    expected=(False,False,True,True,False,False,False,False,True,True,False)
    for seconds,want in zip(samples,expected):
        value=model.window(seconds)
        assert type(value) is bool
        assert value is want
        assert (model.target(seconds)=="off") is (not want)
        json.dumps(dict(afdValid=value),allow_nan=False)


@pytest.mark.parametrize("seconds,active", [(0.,False), (99.,False), (86399.,False), (86400.,False),
                                            (86499.,False), (86500.,True), (86697.,True), (172800.,False)])
@pytest.mark.parametrize("residual", [False, True])
def test_monitoring_frame_json_and_tracking_recovery_across_day_switches(seconds, active, residual):
    model=object.__new__(DayModel)
    model.switches=np.array([100.,200.,300.])
    model.controls=(None,None,None)
    model.standby="off"
    model.s=NS(grids=[NS(shape=(1,16),panel=np.arange(16))])
    model.sc=NS(check=.95,code="test",id="test")
    model.day="DAY-TEST"
    model.info={"rows":[]}
    model.limit=lambda temp,flow:(np.ones(16)*1000,np.ones(16,dtype=bool))
    model.next_control=lambda sec:(sec+1,NS(id="standby"))
    model.civil=lambda sec:str(sec)
    model.day_index=lambda sec:int(sec//86400)+1
    model.geometry=lambda:{"id":"layout-test"}
    control=NS(slot=None,id="standby",on=np.full(16, active or residual, dtype=bool))
    optics=NS(seconds=seconds,ctrl=control,q=[np.ones(16)*200],heat_mw=np.ones(16),dni=0.,transmission=np.ones(16))
    weather=NS(settings={"weather":"clear"},pump="normal")

    frame=runtime_module.monitoring_frame(model,"session-test",1,1.,optics,np.ones((2,8))*530,
                                          np.ones(2)*400,np.ones(2)*400,weather,False)

    assert frame["current"]["state"] == ("tracking" if active else "withdrawing" if residual else "standby")
    assert type(frame["current"]["afdValid"]) is bool
    assert frame["current"]["afdValid"] is active
    assert frame["metrics"]["margin"] == (750. if active else None)
    encoded=json.dumps(frame,allow_nan=False)
    assert json.loads(encoded)["current"]["afdValid"] is active
