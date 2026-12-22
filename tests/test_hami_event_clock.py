"""Analytic regression cases for the sampled twin, with no local plant files."""

import time
from concurrent.futures import Future
from types import SimpleNamespace as NS

import numpy as np
import pytest

from cspaps.hami_v5.events import event_times, thermal_path
from cspaps.hami_v5.execution import VirtualExecution
from cspaps.hami_v5.forecast import Forecast, Intervention
from cspaps.hami_v5.model import Control, DayModel
from cspaps.hami_v5.runtime import Monitor


def controls():
    pose = np.array([[359.0, 200.0], [1.0, 200.0], [2.0, 202.0]])
    return (
        Control.new(pose, np.array([True, True, False]), 0),
        Control.new(np.array([[1.0, 202.0], [300.0, 193.0], [7.0, 195.0]]), np.array([True, False, True]), 1),
    )


@pytest.mark.parametrize("end", [0.0, 20.0, 20.25, 30.0, 180.0, None])
def test_segmented_integral_and_left_limit(end):
    source, _ = controls()
    stop = Control.new(source.pose, np.zeros(3, bool), 1)
    solver = object.__new__(Forecast)
    g = NS(shape=(1, 16), panel=np.arange(16), azimuth_deg=np.arange(16) * 22.5, z=[200.0])
    model = NS(
        s=NS(grids=[g] * 3),
        shapes=[np.ones(16) * 1000] * 3,
        sc=NS(check=0.95),
        civil=str,
        inventory=2000.0,
        setpoint=lambda *args: np.array([426.8, 426.8]),
        factor=lambda t, f: (np.ones((len(t), 16)), np.ones((len(t), 16), bool)),
    )
    solver.m, solver.pool, solver.projector = model, NS(map=map), NS(enabled=False)
    seed = NS(
        seconds=0.0,
        weather=NS(settings=dict(weather="clear", pump_delay=0.25, up=1.0, down=1.0)),
        temp=np.full((2, 8), 290.0),
        flow=np.full(2, 426.8),
        clock=(-120.0, 0.0),
        setpoints=((426.8, 426.8),) * 2,
    )
    action = None if end is None else Intervention(stop, "cut", "day", end - 4, end, "test", (0, 1), 2, 0)

    def optical(t, seed, action, levels, exact):
        c = action.at(t, source) if action else source
        q = np.zeros(16)
        q[0] = 911 + 2 * t if c.on.any() else 0
        return NS(q=tuple(q for _ in levels), heat_mw=q / 100, ctrl=c)

    solver._at = optical
    trial = solver.trial(seed, action)
    d = 180 if end is None else end
    summary = trial.summary
    assert summary["absorbedMWh"] * 3600 == pytest.approx(d * (911 + d) / 100, abs=1e-7)
    assert summary["minimum"] == pytest.approx(39 - 2 * d)
    assert summary["rawMinimum"] == pytest.approx(89 - 2 * d)
    assert summary["violationSeconds"] == pytest.approx(max(0, d - 19.5))
    assert summary["feasible"] is (d <= 19.5)
    if d > 19.5:
        assert summary["first"]["offset"] == pytest.approx(19.5)
    if end is not None:
        assert summary["tightSide"] == "left"
        i = trial.sample(end)
        assert trial.ts[i - 1] == trial.ts[i] and trial.cold[i] == 950
        np.testing.assert_array_equal(trial.temp[i - 1], trial.temp[i])
        np.testing.assert_array_equal(trial.flow[i - 1], trial.flow[i])
        if end in (0.0, 30.0, 180.0):
            assert solver.preview_optics(trial, end).ctrl.id == stop.id


def test_wrapped_aim_and_coincident_cut_add_are_one_rigid_motion():
    old, new = controls()
    move = Intervention(new, "x", "aps", 2.0, 6.0, "test", (0, 1, 2), 1, 1)
    assert move.at(4.0, old).pose[0].tolist() == [0.0, 201.0]
    np.testing.assert_array_equal(move.at(5.0, old).pose[1:], old.pose[1:])
    assert move.at(6.0, old).id == new.id
    np.testing.assert_array_equal(event_times(0, 2, [1.5], [1.0, 1.0]), [0, 1, 1, 1.5, 2])


def test_pump_delay_crossing_and_slope_kink():
    # Demand falls at 1.25, the pump only sees it at 1.75 and arrives at 2.25.
    ts = event_times(0.0, 3.0, (), [1.25])
    d = np.full((len(ts), 2), 400.0)
    d[3:] = 395.0
    t, heat, f, _ = thermal_path(
        ts,
        np.ones((len(ts), 16)),
        d,
        [-1.0, 0.0],
        [[400.0] * 2] * 2,
        dict(pump_delay=0.5, up=10.0, down=10.0),
        np.full(2, 400.0),
        np.full((2, 8), 290.0),
        2000.0,
    )
    np.testing.assert_allclose(f[:, 0], 400.0 - np.clip(t - 1.75, 0.0, 0.5) * 10)
    assert 1.75 in t and 2.25 in t
    assert (heat == 1).all()


@pytest.mark.parametrize("same", [True, False])
@pytest.mark.parametrize("fault", ["none", "missing", "rejected"])
def test_end_of_day_prioritizes_withdrawal_and_keeps_actual_state(same, fault):
    day = object.__new__(DayModel)
    day.switches = np.array([100.0, 200.0, 300.0])
    day.civil = str
    day.s = NS(sector=np.zeros(3, int))
    old, new = controls()
    day.controls = [
        old,
        Control.new(old.pose, old.on, 1),
        Control.new(old.pose if same else new.pose, old.on, 2),
    ]
    day.standby = Control.new(old.pose, np.zeros(3, bool))
    events = []
    e = VirtualExecution(day, day.target(290), "test", NS(evidence=lambda **kw: events.append(kw)))
    e.fault = fault
    slots = [e.tick(t, t, True).slot for t in range(291, 301)]
    assert slots[:9] == [1] * 9 and slots[9] == (2 if same else 1)
    assert len(day.schedule_review()) == int(not same)
    assert events[0]["stage"] == "request" and events[0]["simSecond"] == 293
    assert bool(e.tick(301, 301, True).on.any()) == (fault != "none")
    assert sum(e["stage"] == "request" for e in events) == 1
    assert not day.window(301) and day.window(300.9)
    assert day.next_control(86400)[0] == 86500
    late = VirtualExecution(day, day.target(298.0), "restart", NS(evidence=lambda **kw: True))
    assert late.tick(298.0, 298.0, True).on.any()
    assert late.tick(301.0, 301.0, True).on.any()
    assert not late.tick(306.0, 306.0, True).on.any()


def test_sampling_quarantines_inflight_and_published_advice(tmp_path):
    m = Monitor(tmp_path)
    try:
        ctrl = Control.new(np.zeros((16, 2)), np.ones(16, bool), 0)
        target = Control.new(ctrl.pose, np.zeros(16, bool), 0)
        grid = NS(shape=(1, 16), panel=np.arange(16))
        m.model = NS(
            s=NS(sector=np.zeros(16, int), grids=[grid]),
            sc=NS(check=0.95, code="test", id="test"),
            day="test",
            info={"rows": [{"time": "0"}]},
            civil=str,
            day_index=lambda sec: 1,
            geometry=lambda: {"id": "test"},
            window=lambda sec: True,
            next_control=lambda sec: (1000.0, ctrl),
            target=lambda sec: ctrl,
            optical=lambda t, c, w: NS(
                seconds=t,
                ctrl=c,
                q=[np.full(16, 951 if t == 106 else 900)],
                heat_mw=np.ones(16) * 10,
                dni=800.0,
                transmission=np.ones(16),
            ),
            setpoint=lambda *args: np.full(2, 426.8),
            initial_thermal=lambda o: np.full((2, 8), 450.0),
            inventory=2000.0,
        )
        m.previous = None
        m.next_forecast = 1000.0
        m.flow = np.full(2, 426.8)
        m.weather = NS(settings=dict(weather="clear", pump_delay=0, up=0.0, down=0.0), pump="constant")
        m.execution = VirtualExecution(m.model, ctrl, m.session, m.journal)
        m.capture = NS(stage=lambda *args: None)

        def insert(t):
            opt = Intervention(target, "cut", "aps", t + 12, t + 16, "test", tuple(range(16)), 16, 0)
            m.seed = NS(
                issued=time.time(),
                generation=m.generation,
                seconds=t,
                session=m.session,
                seq=m.seq,
                optics=m.previous,
                weather=m.weather,
            )
            m.seed_inputs = m._inputs(ctrl)
            m.future = Future()
            m.future.set_result(
                dict(
                    state="act",
                    reason="cut",
                    hold={},
                    option=dict(
                        origin="aps",
                        indices=list(range(16)),
                        startOffset=12,
                        effectiveOffset=16,
                        plan=target.id,
                    ),
                    previews={"advice": NS(valid=True, intervention=opt, summary=dict(feasible=True))},
                )
            )

        def step(t):
            m.model.limit = lambda *args: (np.full(16, 1000.0), np.full(16, t != 108))
            m._step(t, time.time(), time.monotonic())

        step(105)
        insert(105)
        m._publish_forecast(time.time(), time.monotonic())
        old = m.forecast["id"]
        assert m.current("virtual")["assessment"]["virtualExecutable"]
        insert(105)
        for t in range(106, 110):
            m.next_forecast = 1000.0
            step(t)
            if t == 106:
                m._publish_forecast(time.time(), time.monotonic())
            assert not m.trials and not m.preview_cache and not m.forecast
            with pytest.raises(ValueError):
                m._command(dict(action="apply-virtual-advice", id=old), t, time.time())
        assert m.metrics["discardedForecasts"] == 1
        assert any(e["state"] == "forecast_revoked" for e in m.journal.log("virtual", m.session))
        insert(109)
        m._publish_forecast(time.time(), time.monotonic())
        cmd = dict(action="apply-virtual-advice", id=m.forecast["id"])
        assert cmd["id"] != old
        assert m._command(cmd, 109.0, time.time())["ok"]
        with pytest.raises(ValueError):
            m._command(cmd, 109.0, time.time())
        assert m.execution.active()
    finally:
        m.executor.shutdown()
        m.day_loader.shutdown()
        m.journal.close()


@pytest.mark.parametrize("e", [1.0, 3.0, 5.0])
def test_two_outlets_have_a_gap_just_touch_or_overlap(e):
    from cspaps.hami_v3.event_audit import duration

    # On a 4 s step W8 is hot at first, E8 may cross later.
    # Taking max of each endpoint before interpolation would falsely fill any gap.
    a = np.array([[e, -3.0], [-3.0, e]])
    assert duration([0, 4], a) == pytest.approx((min(4.0, 8 * e / (e + 3)), 0, 4))
    assert duration([0, 4], a[:, 1]) == pytest.approx((4 * e / (e + 3), 12 / (e + 3), 4))
    assert duration([1, 1], a) == (0.0, None, None)
    assert duration([0, 4], np.stack((a, a), axis=1)) == pytest.approx(duration([0, 4], a))
    assert duration([0, 4], [[0, -1], [0, 0]]) == (0.0, None, None)
    assert duration([0, 1, 1, 3], [[-1, -9], [1, -9], [-9, 1], [-9, -7]]) == pytest.approx((0.75, 0.5, 1.25))
