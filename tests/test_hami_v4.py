"""Independent units and archive round trips for the Hami APS engineering prototype."""

from __future__ import annotations

import hashlib
from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace as Bag
from unittest.mock import patch

import numpy as np
import pytest
from scipy.linalg import expm

from cspaps.hami import (
    PATH_INDEX,
    SALT_CP_J_KG_K,
    SALT_INLET_C,
    SERIES_PATHS,
    salt_temperatures,
)
from cspaps.hami_v3.common import MASS
from cspaps.hami_v4 import archive, movie, resources, server
from cspaps.hami_v4.dispatch import effect
from cspaps.hami_v4.exchange import Scene, decoded, encoded, load_scene
from cspaps.hami_v4.field import supports
from cspaps.hami_v4.inventory import Window, inventories
from cspaps.hami_v4.physics import (
    advance,
    clock,
    environment,
    interval_over,
    pump_ramp,
    scan,
)
from cspaps.hami_v4.shots import frames
from cspaps.hami_v4.sky import make_sky, transmission
from cspaps.hami_v4.spec import (
    DEFAULT,
    OUT,
    VERSION,
    case,
    digest,
    normalize,
    read,
    write,
)


def test_input_is_immutable_and_normalized_to_beijing():
    req = {"cloud": {"radius": 294}, "time": "2026-06-21T05:42Z", "unavailable": ["K3", "K3", "A1"]}
    cfg, sc = normalize(req)
    assert cfg["time"] == "2026-06-21T13:42:00+08:00"
    assert cfg["cloud"]["depth"] == 0.9
    assert cfg["unavailable"] == ["A1", "K3"]
    assert sc.check == 0.95 and sc.work == 0.938
    cfg["cloud"]["radius"] = 99
    assert req["cloud"]["radius"] == 294 and DEFAULT["cloud"]["radius"] == 410
    assert normalize(cfg)[1].id == sc.id
    assert normalize({"modifier": "combined"})[1].id != sc.id


@pytest.mark.parametrize(
    "invalid",
    [
        {"pump": "DCS"},
        {"inventory": np.nan},
        {"age": 16},
        {"delay": 1.5},
        {"dt": True},
        {"dni": -1},
        {"flow": [100, 0]},
        {"flow": [100, 500]},
        {"flow": [100]},
        {"pump": "custom", "targets": [[2, 120, 130]]},
        {"pump": "custom", "targets": [[0, 100, 100], [0, 210, 210]]},
        {"cloud": {"speed": 66}},
        {"cloud": {"direction": "E"}},
        {"scenario": "S0-P3"},
        {"guard_inventory": "false"},
        {"initial": "manual", "initial_outlets": [130]},
        {"trial": "unavailable"},
    ],
)
def test_reject_bad_state(invalid):
    with pytest.raises(ValueError):
        normalize(invalid)


def test_timeout_is_not_infeasibility():
    with pytest.raises(TimeoutError):
        normalize(case("F-timeout"))


def test_no_local_limit_leak_to_background():
    _, sc = normalize(dict(scenario="S1-P3", modifier="flow"))
    q = sc.shape(np.array([0, 1]), np.array([0.5, 0.5]))
    np.testing.assert_allclose(q, [735.0, 1000.0])
    factors, valid = sc.correction_array(np.full((2, 16), 430.0), np.array([[213.4, 200], [90.0, 426.8]]))
    assert factors[0, 0] == pytest.approx(0.95)
    np.testing.assert_array_equal(factors[:, 1:], 1.0)
    assert np.isnan(factors[1, 0]) and not valid[1, 0]
    assert valid[1, 1:].all()


def test_clock_holds_command_until_exact_effect_including_boundaries():
    base = np.arange(5.0)
    ix, acts = clock(base, [(0, 1), (1, 1), (2, 2), (4, 0), (5, 5)], 0)
    np.testing.assert_array_equal(base[ix], [0, 0, 1, 2, 2, 3, 4, 4])
    np.testing.assert_array_equal(acts, [0, 1, 1, 1, 2, 2, 2, 0])
    with pytest.raises(ValueError):
        clock(base, [(2, 0), (2, 1)], 0)
    with pytest.raises(ValueError):
        clock(base, [(0.75, 1)], 0)
    ev = effect(Bag(cfg={"delay": 8}, labels=["base", "cut"]), 75, 1)
    assert ev["effective"] == 83 and ev["request"] < ev["delivered"] < ev["effective"] < ev["ack"]


def test_flow_ramp_is_not_instant_and_integrates_partial_steps():
    q = np.array([[103.0, 98.0], [97.0, 100.5], [97.0, 100.5], [97.0, 100.5]])
    flow, mid = pump_ramp([100.0, 100.0], q, 1.0, 2.0, 4.0)
    np.testing.assert_allclose(flow, [[100, 100], [102, 98], [98, 100], [97, 100.5]])
    np.testing.assert_allclose(mid, [[101, 98.5], [100, 99], [97.125, 100.4375], [97, 100.5]])
    fixed, mean = pump_ramp([100.0, 100.0], q, 0.5, 0.0, 0.0)
    np.testing.assert_array_equal(fixed, 100)
    np.testing.assert_array_equal(mean, fixed)


def sky_bank(**kw):
    cfg, sc = normalize(kw)
    s = Bag(model=Bag(field=Bag(xyz=np.array([[0.0, 0.0, 0.0], [170, 720, 2], [263, 731, 3]]))))
    sky = make_sky(s, cfg)
    thermal = (1 - 0.5 * (1 - sky.trans[:, 1]))[None, :, None] * np.ones((1, len(sky.knots), 16))
    return Bag(cfg=cfg, sc=sc, sky=sky, plan=Bag(flows=np.array(cfg["flow"])), thermal=thermal)


def test_custom_pump_delay_precedes_ramp():
    bank = sky_bank(pump="custom", targets=[[0, 320, 324], [50, 320, 324]], up=3, down=2, pump_delay=4)
    obs = environment(bank, 10)
    np.testing.assert_allclose(obs.flow[:5], 426.8)
    np.testing.assert_allclose(obs.flow[5], [424.8, 424.8])
    np.testing.assert_allclose(obs.flow[10], [414.8, 414.8])


def test_weather_publishing_does_not_leak_future_observations():
    late = sky_bank(early=0)
    early = sky_bank(early=12)
    obs = environment(early, 240)
    before = environment(early, 240, issue=45, observed=obs)
    control = environment(late, 240)
    assert not np.array_equal(obs.phase, control.phase)
    np.testing.assert_array_equal(before.phase, control.phase)
    np.testing.assert_array_equal(before.flow, control.flow)
    obs.phase[46:] = 10000
    obs.flow[46:] = np.nan
    masked = environment(early, 240, issue=45, observed=obs)
    np.testing.assert_array_equal(masked.phase, before.phase)
    np.testing.assert_array_equal(masked.flow, before.flow)
    changed = environment(early, 240, issue=120, observed=environment(early, 240))
    assert changed.phase[120] == 132 and changed.phase[-1] == 252


@pytest.mark.parametrize("weather", ("clear", "wide", "local", "short", "break", "broken", "custom"))
def test_cloud_events_physical_range_and_linear_weather_clock(weather):
    s = sky_bank(weather=weather).sky
    assert (np.diff(s.knots) > 0).all() and s.trans.max() <= 1 and s.trans.min() >= 0
    np.testing.assert_allclose(s.at(-1), 1)
    np.testing.assert_allclose(s.at(1000), 1)
    j = len(s.knots) // 2 - 1
    np.testing.assert_allclose(s.at((s.knots[j] + s.knots[j + 1]) / 2), (s.trans[j] + s.trans[j + 1]) / 2)
    q = transmission(
        np.array([[0.0, 0.0], [50.0, 0.0], [100.0, 0.0]]), [[[0, 0, 100, 0.65], [0, 0, 200, 0.35]]]
    )
    np.testing.assert_allclose(q, [[0.35 * 0.65, 0.35 * 0.65, 0.65]])


def test_serial_two_paths_steady_and_transient_cross_zone():
    assert tuple(SERIES_PATHS["A"]) == ("E1", "E2", "E3", "E4", "W5", "W6", "W7", "W8")
    assert tuple(SERIES_PATHS["B"]) == ("W1", "W2", "W3", "W4", "E5", "E6", "E7", "E8")
    power = np.arange(4, 20, dtype=float)
    flow = np.array([315.0, 325.0])
    initial = salt_temperatures(power, flow)
    ts = np.array([0.0, 1.0, 1.0, 2.0, 45.0])
    v = advance(ts, initial, np.tile(flow, (5, 1)), np.tile(power, (5, 1)), 2000.0, PATH_INDEX)
    np.testing.assert_allclose(v, np.tile(initial, (5, 1, 1)), rtol=0, atol=1e-10)
    shifted = np.tile(power, (5, 1))
    shifted[2:, PATH_INDEX[0, 3]] += 10
    w = advance(ts, initial, np.tile(flow, (5, 1)), shifted, 2000.0, PATH_INDEX)
    np.testing.assert_allclose(w[1], w[2])
    np.testing.assert_allclose(w[:, 1], v[:, 1], atol=1e-10)
    assert w[-1, 0, 4] > v[-1, 0, 4] and w[-1, 0, 7] > v[-1, 0, 7]


@pytest.mark.parametrize("inventory", MASS)
def test_thermal_kernel_against_independent_matrix_exponential(inventory):
    rng = np.random.default_rng(7810)
    t = np.array([0.0, 0.25, 1.0, 2.0, 9.0])
    mass = rng.uniform(150, 425, (5, 2))
    loads = rng.uniform(0.0, 24.0, (5, 16))
    temp = rng.uniform(320.0, 490.0, (2, 8))
    trace = advance(t, temp, mass, loads, inventory, PATH_INDEX)
    for i, dt in enumerate(np.diff(t)):
        for j, path in enumerate(PATH_INDEX):
            m = mass[i, j]
            M = np.zeros((9, 9))
            M[:8, :8] = (np.eye(8, k=-1) - np.eye(8)) * m / inventory
            M[:8, 8] = (loads[i, path] + loads[i + 1, path]) * 0.5e6 / inventory / SALT_CP_J_KG_K
            M[0, 8] += SALT_INLET_C * m / inventory
            target = expm(M * dt) @ np.r_[trace[i, j], 1]
            np.testing.assert_allclose(trace[i + 1, j], target[:8], rtol=0, atol=3e-10)


def test_safety_line_not_global_peak_and_zero_limit():
    q = np.array([[[860.0, 1000.0, 1.0], [860.0, 1000.0, 1.0]]])
    v, ids = scan(
        np.array([0]),
        np.array([0]),
        np.array([0.0]),
        q,
        np.zeros(3, int),
        np.array([900.0, 1100.0, 0.0]),
        np.ones((1, 16)),
        0.95,
        0.938,
    )
    assert ids[0, 0] == 1 and ids[0, 2] == 0 and v[0, 2] == pytest.approx(-5.0)
    assert v[0, 4] == 860 and v[0, 5] == 900 and v[0, 3] == -1.0


def test_dominance_pruning_bound_covers_interpolated_state():
    rng = np.random.default_rng(2031)
    panel = np.tile(np.arange(16), 90)
    shape = rng.uniform(600.0, 1320.0, len(panel))
    shape[0] = 0.0
    fields = rng.uniform(0, 1160, (5, len(panel)))
    fields[:, 0] = 0
    keep = supports(fields, shape, panel, 0.95, 0.938)
    assert len(keep) < len(panel)
    times = np.arange(168)
    f = rng.uniform(0, 1, len(times))
    multi = rng.uniform(0.1, 1, (len(times), 16))
    multi[0] = 1.0

    def compare(k):
        return scan(
            np.zeros(len(times), int),
            times % 4,
            f,
            fields[:, k][None],
            panel[k],
            shape[k],
            multi,
            0.95,
            0.938,
        )[0]

    np.testing.assert_allclose(compare(keep), compare(slice(None)), rtol=0, atol=1e-10)


def test_interval_union_for_changing_hotspot_and_instant_removal():
    # Offending ranges [0,2.5) and (7.5,10], both endpoints have max=101.
    q = np.array([[[101.0, 97.0], [97.0, 101.0]], [[0.0, 0.0], [0.0, 0.0]]])
    t = np.array([0.0, 10.0, 10.0, 20.0])
    total, first, last, cell = interval_over(
        t,
        np.array([0, 0, 1, 1]),
        np.zeros(4, int),
        np.array([0.0, 1.0, 1.0, 1.0]),
        q,
        np.array([0, 1]),
        np.full(2, 100.0),
        np.ones((4, 16)),
        1.0,
    )
    assert total == pytest.approx(5.0) and first == 0 and last == 10.0 and cell == 0


def test_group_check_uses_one_common_candidate():
    bank = sky_bank()
    models = inventories(bank)
    assert len(models) == 5
    calls = []

    @dataclass
    class Scenario:
        state: list
        temp: list
        valid: list
        summary: dict

    def fake(b, env, start, end, state, temp, events, details):
        calls.append((b.cfg["inventory"], start, list(events)))
        ok = b.cfg["inventory"] > 1500
        return Scenario(
            state=[state],
            temp=[np.zeros((2, 8))],
            valid=[True],
            summary=dict(
                first=None if ok else 112.0,
                valid=True,
                passed=ok,
                peak_a=540 if ok else 569.0,
                peak_b=537,
                min_left=5.0 if ok else -1.0,
            ),
        )

    with patch("cspaps.hami_v4.inventory.simulate", side_effect=fake):
        w = Window(models, None, 75, None, [], None, 255)
        h = w.predict([], details=True)
        assert not h.summary["passed"] and h.summary["peak_a"] == 569
        assert h.summary["witness_kg"] == 1500
        w.predict([(83.0, 5)])
    assert len(calls) == 15 and all(c[2] == [(83.0, 5)] for c in calls[-5:])


def test_resource_failure_precedes_allocation_and_render_lock(tmp_path, monkeypatch):
    monkeypatch.setenv("HAMI_V4_LOCK_DIR", str(tmp_path))
    assert movie.active_job() is None
    with movie.render_slot("FILM-01"):
        assert movie.active_job() == "FILM-01"
        with pytest.raises(BlockingIOError):
            with movie.render_slot("FILM-02"):
                pass
    assert movie.active_job() is None
    with patch.object(resources, "memory_budget", return_value=(256, 24.5)):
        with pytest.raises(MemoryError):
            resources.ensure_capacity(tmp_path, 1)
    with (
        patch.object(resources, "memory_budget", return_value=(256, 126)),
        patch.object(resources.shutil, "disk_usage", return_value=Bag(free=1)),
    ):
        with pytest.raises(OSError):
            resources.ensure_capacity(tmp_path, 1)


def tiny_scene():
    """Two mirrors, two controls, a shared motion boundary at 83 s."""
    cfg, scenario = normalize({})
    times = [0.0, 83.0, 83.0, 158.0, 158.0, 360.0]
    states = [0, 0, 1, 1, 0, 0]

    def frame(t, state):
        return dict(
            t=t,
            phase=t,
            action=state,
            mw=4.0 - state,
            temp=[[300.0] * 8] * 2,
            valid=True,
            left=93.0,
            fd=100.0,
            factor=[1.0] * 16,
            flow=[426.8, 426.8],
        )

    controls = {}
    for k in [0, 1]:
        controls[str(k)] = dict(
            count=2 - k,
            on=encoded([1 - k, 1], "u1"),
            pose=encoded([[11.0, 196], [34.0, 201]]),
            plan="plan" + str(k),
            q=encoded(np.array([[100.0 - 50 * k] * 16, [50.0 - 25 * k] * 16])),
        )
    branches = {}
    for key in ["aps", "hold"]:
        branches[key] = dict(
            id="V4-tiny",
            branch=key,
            decisions=[],
            summary={"title": key},
            commands=[] if key == "hold" else [dict(action=1), dict(action=0)],
            frames=[frame(t, k if key == "aps" else 0) for t, k in zip(times, states)],
        )
    return dict(
        id="V4-tiny",
        input_id="xy",
        origin="V4",
        cfg=cfg,
        config_digest=digest(cfg),
        version=VERSION,
        scenario=scenario.info,
        grid=[1, 16],
        knots=[0.0, 120.0],
        shape=encoded([1000.0] * 16),
        xyz=encoded([[100, 2, 3], [75, 217, 5]]),
        kks=["K1", "K2"],
        sectors=encoded([0, 1], "u1"),
        available=encoded([1, 1], "u1"),
        sun=[0.0, 0.0, 1.0],
        trans=encoded([[1.0, 0.75], [0.5, 0.0]]),
        panels=list(range(16)),
        controls=controls,
        start=0.0,
        end=360.0,
        branches=branches,
        clouds=[[[0.0, 20.0, 50.0, 0.0]], [[50.0, 80.0, 50.0, 0.5]]],
        receiver=dict(radius=7.075),
        check=0.95,
    )


def make_scene_files(root):
    m = tiny_scene()
    write(root / "scene.json", m)
    data = read(root / "scene.json")
    meta = {
        k: data[k] for k in ("id", "version", "cfg", "config_digest", "input_id", "origin", "scenario")
    }
    sig = hashlib.sha256((root / "scene.json").read_bytes()).hexdigest()
    write(
        root / "manifest.json",
        dict(
            **meta,
            scenario_id=data["scenario"]["id"],
            files={"scene.json": sig},
            summary={k: v["summary"] for k, v in data["branches"].items()},
        ),
    )
    return sig


def test_atomic_publication_offline_integrity(tmp_path):
    root = tmp_path / "V4-tiny"
    root.mkdir()
    model = tiny_scene()
    model.update(case="B")
    archive.publish(root, model, 0.0)
    assert (root / "manifest.json").exists() and not (root / "manifest.tmp").exists()
    scene = load_scene(root, root.name)
    before = scene.frame("aps", 83, "before")
    after = scene.frame("aps", 83)
    assert before["mask"].sum() == 2 and after["mask"].sum() == 1
    np.testing.assert_allclose(after["fd"] * 2, before["fd"])
    np.testing.assert_array_equal(after["normals"][0], [0, 0, 1])
    np.testing.assert_array_equal(before["tau"], after["tau"])
    np.testing.assert_allclose(after["margin"], 950.0 - after["fd"])
    html = archive.standalone(root)
    assert "/*BOOT*/" not in html and "年度计算" not in html
    assert "script src=" not in html and 'link rel="stylesheet"' not in html
    assert scene.signature in html
    (root / "scene.json.gz").write_bytes(b"damaged")
    with pytest.raises(ValueError):
        archive.standalone(root)


def test_corrupt_run_never_publishes(tmp_path):
    model = tiny_scene()
    model["controls"]["0"]["count"] = 998
    with pytest.raises(ValueError):
        archive.publish(tmp_path, model, 0)
    assert not (tmp_path / "manifest.json").exists()
    assert (tmp_path / "invalid.json").exists()


def test_scene_and_manifest_cannot_cross_runs(tmp_path):
    sig = make_scene_files(tmp_path)
    model = load_scene(tmp_path, "V4-tiny", sig)
    with pytest.raises(ValueError):
        load_scene(tmp_path, "V4-other")
    with pytest.raises(ValueError):
        load_scene(tmp_path, "V4-tiny", "bad")
    for key, ts, side in [
        ("a", 83, "after"),
        ("aps", np.nan, "after"),
        ("aps", 361, "after"),
        ("aps", 83, "unknown"),
    ]:
        with pytest.raises(ValueError):
            model.frame(key, ts, side)
    p = tmp_path / "manifest.json"
    meta = read(p)
    meta["cfg"]["time"] = "2027-01-01"
    write(p, meta)
    with pytest.raises(ValueError):
        load_scene(tmp_path)
    data = deepcopy(model.data)
    data["branches"]["aps"]["branch"] = "hold"
    with pytest.raises(ValueError):
        Scene(data)


def test_scene_fractional_factor_and_unavailable_state_rejection():
    m = tiny_scene()
    s = Scene(m)
    f = s.frame("aps", 83)
    np.testing.assert_allclose(
        f["dni"], 800 * (np.array([1.0, 0.75]) + 83 / 120 * np.array([-0.5, -0.75]))
    )
    assert len(decoded(encoded([1.0, 2.0]))) == 2
    m["available"] = encoded([1, 0], "u1")
    with pytest.raises(ValueError):
        Scene(m)


def test_movie_clocks_preserve_event_seconds_and_hold_reference():
    scene = Scene(tiny_scene(), "test-hash")
    cfg = movie.check_options(scene, dict(style="story", duration=60, width=1920, fps=24))
    timeline = frames(scene, cfg)
    assert len(timeline) == 1800
    for i, row in enumerate(timeline[:1440]):
        assert row["frame"] == i + 1 and row["sha"] == "test-hash"
        f = scene.frame(row["branch"], row["requested_s"])
        assert row["sim_s"] == f["record"]["t"] and row["online"] == f["mask"].sum()
        if "reference" in row:
            pair = timeline[row["reference"] - 1]
            assert pair["branch"] == "hold" and pair["sim_s"] == row["sim_s"] and pair["online"] == 2
            assert row["eye"] == pair["eye"]
    assert timeline[0]["sim_s"] == 0 and timeline[1439]["sim_s"] == 360
    assert {r["camera"] for r in timeline} == set("1245678")


def test_path_camera_shortest_angle_wraps():
    scene = Scene(tiny_scene(), "test")
    path = [
        dict(to=[0.0, 0.0, 20.0], radius=150.0, pitch=0.3, yaw=theta, fov=60.0) for theta in (3.1, -3.1)
    ]
    cfg = movie.check_options(scene, dict(style="path", duration=1, width=640, fps=12, path=path))
    timeline = frames(scene, cfg)
    assert all(row["eye"][1] < -135 for row in timeline)


@pytest.mark.parametrize(
    "data",
    [
        dict(style="story", duration=0),
        dict(width=1888),
        dict(samples=200),
        dict(sha="other"),
        dict(cameras=["9"]),
        dict(style="path", path=[]),
        dict(branch="unexpected"),
        dict(speed=-2),
        dict(start=440),
        dict(unknown="task"),
    ],
)
def test_reject_bad_render_request(data):
    with pytest.raises(ValueError):
        movie.check_options(Scene(tiny_scene(), "test"), data)


def test_day_selection_digest_and_loopback(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "OUT", tmp_path)
    root = tmp_path / "days" / "DAY-X"
    rows = [dict(time="12:00", plan_id="p")]
    write(root / "result.json", dict(day_id=root.name, rows=rows, digest=digest(rows)))
    assert server.get_day("DAY-X")["rows"] == rows
    write(root / "result.json", dict(day_id=root.name, rows=[], digest=digest(rows)))
    with pytest.raises(ValueError):
        server.get_day("DAY-X")
    local = Bag(
        server=Bag(server_port=8765),
        headers={"Host": "localhost:8765", "Origin": "http://localhost:8765"},
    )
    assert server.Twin.local(local, True)
    local.headers["Origin"] = "http://localhost:8766"
    assert server.Twin.local(local) and not server.Twin.local(local, True)
    local.headers["Host"] = "external"
    assert not server.Twin.local(local)
    assert "V4 三维控制台" in server.bridge() and "?v3=" in server.bridge()


def test_live_reference_and_guard_when_available():
    if not (OUT / "showcase.json").is_file():
        pytest.skip("No local archive")
    pin = read(OUT / "showcase.json")
    if "G" not in pin:
        pytest.skip("Before joint-inventory validation")
    b = load_scene(archive.folder_for(pin["B"])).data
    g = load_scene(archive.folder_for(pin["G"])).data
    assert b["static"]["plan_id"] == g["static"]["plan_id"]
    assert len(b["kks"]) == 14500
    assert [r["passed"] for r in b["branches"]["aps"]["inventory"]] == [False, False, True, True, True]
    assert all(r["passed"] for r in g["branches"]["aps"]["inventory"])
    assert not b["branches"]["hold"]["summary"]["passed"]
    assert b["branches"]["aps"]["summary"]["gain_mwh"] == pytest.approx(0.523697598, abs=1e-7)
    assert b["branches"]["aps"]["decisions"][0]["issue"] == 0
    for d in b["branches"]["aps"]["decisions"]:
        assert d["projection"][0]["t"] == d["issue"] and d["projection"][-1]["t"] == d["issue"] + 180
        assert d["published"] >= d["issue"] and d["end"] == d["issue"] + 180


def test_exact_dark_field_pruning_same_grid_witnesses():
    panel = np.tile(np.arange(16), 150)
    shape = np.repeat(np.linspace(920, 680, 150), 16)
    shape[0] = 0
    q = np.zeros((3, len(shape)))
    kept = supports(q, shape, panel, 0.95, 0.938)
    assert len(kept) <= 48
    factors = np.tile(np.linspace(0.6, 1, 16), (4, 1))
    factors[1, 2] = 0.02

    def test_cells(k):
        v, i = scan(
            np.zeros(4, int),
            np.arange(4) % 2,
            np.linspace(0, 1, 4),
            q[:, k][None],
            panel[k],
            shape[k],
            factors,
            0.95,
            0.938,
        )
        return v, k[i]

    av, ai = test_cells(np.arange(len(shape)))
    bv, bi = test_cells(kept)
    np.testing.assert_array_equal(av, bv)
    np.testing.assert_array_equal(ai, bi)


def test_applied_day_mask_takes_precedence_and_is_sealed(tmp_path):
    from cspaps.hami_v3.common import key, sha
    from cspaps.hami_v4.day_export import checked_plan

    token = "b" * 64
    p = tmp_path / token
    p.mkdir()
    on = np.array([True, False])
    pose = np.array([[11.25, 206], [348.75, 195]])
    row = dict(token="a" * 64, applied=token, plan_id=key(pose, on), online=1)
    np.savez(p / "plan.npz", on=on, pose=pose)
    write(
        p / "plan.json",
        dict(scenario_id="s", token=token, plan_id=row["plan_id"], payload_sha256=sha(p / "plan.npz")),
    )
    actual, target = checked_plan(row, "s", on, tmp_path)
    assert np.array_equal(on, actual) and np.array_equal(target, pose)
    for malformed in [dict(applied="../other"), dict(online=0), dict(plan_id="q")]:
        with pytest.raises(ValueError):
            checked_plan(dict(row, **malformed), "s", on, tmp_path)
    with pytest.raises(ValueError):
        checked_plan(row, "s", ~on, tmp_path)
    np.savez(p / "plan.npz", on=on, pose=pose + 1)
    with pytest.raises(ValueError):
        checked_plan(row, "s", on, tmp_path)


def test_day_buffer_uses_left_limit_and_excludes_replaced_checks():
    from cspaps.hami_v4.day import buffer_kw, schedule_margin

    for v in [-1, 51, None, "2", float("nan"), True]:
        with pytest.raises(ValueError):
            buffer_kw(v)
    assert buffer_kw(2) == 2
    rows = [dict(time="a", plan_id="A", min_left=10), dict(time="b", plan_id="B", min_left=9)]
    history = [
        dict(from_time="a", time=t, plan_id="A", min_left=x, terminal=t == "b", superseded=x < 0)
        for t, x in [("b", -100), ("mid", 4), ("b", 0.004)]
    ]
    result = schedule_margin(rows, history, 2)
    assert result["tight"]["side"] == "切换前" and result["tight"]["min_left"] == 0.004
    assert result["shortfalls"] == 1 and schedule_margin(rows, history, 0)["shortfalls"] == 0
    with pytest.raises(ValueError):
        schedule_margin(rows, history[:-1], 0)
    history[-1]["plan_id"] = "B"
    with pytest.raises(ValueError):
        schedule_margin(rows, history, 0)


def test_refinement_applies_inventory_and_step_gate():
    from cspaps.hami_v4.refine import TRACKS, aggregate

    samples = [
        dict(
            nominal=(mass == 2000),
            branch=k,
            dt=dt,
            passed=(mass == 2000 or dt == 1),
            min_left=1,
            peak_a=(564 if mass == 2000 else 566),
            peak_b=562,
        )
        for k in TRACKS
        for mass in (1500, 2000)
        for dt in (1, 0.25)
    ]
    simple = aggregate(samples, False)["aps"]
    assert (
        simple["passed"]
        and not simple["all_inventory"]
        and simple["peak_c"] == 564
        and simple["samples"] == 2
    )
    guarded = aggregate(samples, True)["aps"]
    assert not guarded["passed"] and guarded["peak_c"] == 566 and guarded["failed_count"] == 1
    samples[-1]["passed"] = False
    assert not aggregate(samples, False)["aps"]["passed"]
    with pytest.raises(ValueError):
        aggregate(samples[4:], True)


def test_refinement_seal_prevents_cross_run_and_modified_csv(tmp_path, monkeypatch):
    from cspaps.hami_v3.common import sha
    from cspaps.hami_v4 import refine

    monkeypatch.setattr(refine, "OUT", tmp_path)
    identifier = "V4-case"
    p = refine.folder(identifier)
    p.mkdir(parents=True)
    assert refine.saved(identifier, "sig") is None
    (p / "samples.csv").write_text("peak\n564\n")
    data = dict(id=identifier, scene_sha="sig", samples_sha=sha(p / "samples.csv"), passed=True)
    write(p / "result.json", dict(data, seal=digest(data)))
    assert refine.saved(identifier, "sig")["passed"]
    with pytest.raises(ValueError):
        refine.saved(identifier, "old")
    write(p / "result.json", dict(data, passed=False, seal=digest(data)))
    with pytest.raises(ValueError):
        refine.saved(identifier, "sig")
    write(p / "result.json", dict(data, seal=digest(data)))
    (p / "samples.csv").write_text("peak\n565\n")
    with pytest.raises(ValueError):
        refine.saved(identifier, "sig")


def test_story_tracks_joint_request_instead_of_fixed_nominal_seconds():
    m = tiny_scene()
    m["cfg"]["guard_inventory"] = True
    m["config_digest"] = digest(m["cfg"])
    m["branches"]["aps"]["commands"] = [
        dict(action=1, request=90, effective=98),
        dict(action=0, request=135, effective=143),
    ]
    for r, t in zip(m["branches"]["aps"]["frames"], [0, 98, 98, 143, 143, 360]):
        r["t"] = r["phase"] = t
    m["branches"]["hold"]["summary"]["first_optical"] = 111.82
    scene = Scene(m, "G")
    cfg = movie.check_options(scene, dict(style="story", duration=60, width=1920, fps=24))
    clock = frames(scene, cfg)
    assert {e["camera"] for e in clock} == set("1235678")
    at_request = clock[24 * 35]
    assert 90 <= at_request["requested_s"] < 91 and at_request["action"] == 0
    changed = next(e for e in clock if e["action"] == 1)
    assert changed["camera"] == "7" and changed["sim_s"] == 98
    assert clock[changed["reference"] - 1]["branch"] == "hold"


def test_wide_group_only_changes_dispatch_clock_and_inventory():
    s = normalize(case("E-space"))[0]
    for k, target, step, guard in [
        ("W-near", "near", 1, False),
        ("W-all", "all", 0.25, False),
        ("W-guard", "all", 0.25, True),
    ]:
        w = normalize(case(k))[0]
        assert w == dict(s, dispatch=target, tail=900, dt=step, guard_inventory=guard)


def test_separate_gain_mask_for_step_failure_even_when_original_passes():
    from cspaps.hami_v4 import refine

    summary = dict(
        passed=True, valid=True, mean_online=100, min_online=90, changed=10, energy=4.0, gain_mwh=0.5
    )
    meta = dict(
        id="V4-X",
        files={"scene.json": "sha"},
        summary={k: dict(summary) for k in refine.TRACKS},
        scenario_id="s",
    )
    stats = dict(passed=True, samples=5, failed_count=0, all_inventory=True, peak_c=564.5, min_left=1.6)
    report = dict(
        guard=False,
        inventory=2000,
        steps=[0.25, 0.125],
        seal="seal",
        stats={k: dict(stats) for k in refine.TRACKS},
    )
    with patch.object(refine, "saved", return_value=report):
        assert refine.reviewed(meta)["outcomes"][-1]["gain_mwh_th"] == 0.5
        for mode in ("aps", "conservative"):
            report["stats"][mode]["passed"] = False
            rows = refine.reviewed(meta)["outcomes"]
            assert all(
                v["original_passed"] and not v["comparison_allowed"] and v["gain_mwh_th"] is None
                for v in rows
            )
            report["stats"][mode]["passed"] = True
    assert meta["summary"]["aps"]["gain_mwh"] == 0.5


@pytest.mark.parametrize(
    "code,low,middle,high",
    [
        ("S3-P0", 1000, 1000, 1000),
        ("S1-P3", 630, 735, 630),
        ("S2-P3", 765, 892.5, 765),
        ("S3-P3", 900, 1050, 900),
        ("S4-P3", 1035, 1207.5, 1035),
        ("S5-P3", 1170, 1365, 1170),
    ],
)
def test_console_preview_uses_solver_curves_and_physical_endpoints(code, low, middle, high):
    from cspaps.hami_v4.batch import preview

    cfg = {"scenario": code, "modifier": "off_fixed", "scope": "all_panels"}
    scene = normalize(cfg)[1]
    result = preview(dict(cfg=cfg, panel="W8", u=0.75))
    curve = result["curve"]
    np.testing.assert_allclose(np.array(curve["L"])[[0, 50, 100]], [low, middle, high])
    np.testing.assert_allclose(curve["work"], 0.938 * np.array(curve["L"]))
    np.testing.assert_allclose(curve["check"], 0.95 * np.array(curve["L"]))
    assert result["scenario"]["id"] == scene.id and len(result["curves"]) == 10
    assert result["sample"]["limit"] == scene.query("W8", 0.75)["limit"]
    assert result["curves"][code[:2]] == result["curves"][code[3:]] == curve["L"]


def test_preview_preserves_panel_scope_and_compound_correction():
    from cspaps.hami_v4.batch import preview

    base = dict(
        cfg={"modifier": "combined", "scope": ["E1", "E2"], "beta": 0.2, "background": "S4-P3"},
        state={"temperature": 427.5, "flow": 213.4},
    )
    result = preview(base)
    assert result["sample"]["limit"] == pytest.approx(902.5)
    assert result["sample"]["check"] == pytest.approx(857.375)
    assert not result["curve"]["base_only"]
    assert preview({"cfg": base["cfg"]})["curve"]["base_only"]
    background = preview(dict(base, panel="W1"))
    assert not background["local"] and not background["curves"]
    assert background["sample"]["limit"] == 1207.5
    with pytest.raises(ValueError, match="有效域"):
        preview(dict(base, state={"temperature": 427.5, "flow": 0}))
    with pytest.raises(ValueError):
        preview(dict(base, u=-0.1))


def test_preview_handles_nonuniform_csv_knots_with_no_preset_substitution():
    from cspaps.hami_v4.batch import preview, scenarios

    tab = "panel,u,value,type,unit\nE1,0,500,absolute,kW/m2\nE1,.137,720,absolute,kW/m2\nE1,1,700,absolute,kW/m2"
    cfg = {"source": "csv", "csv": tab, "modifier": "off_fixed", "scope": "E1"}
    result = preview(dict(cfg=cfg, u=0.137))
    assert 0.137 in result["curve"]["u"] and not result["curves"]
    assert result["sample"]["limit"] == 720
    assert result["scenario"]["sha256"] == hashlib.sha256(tab.encode()).hexdigest()
    with pytest.raises(ValueError):
        scenarios(dict(cfg=cfg, profiles=[dict(scenario="S3-P0")]))


def test_afd_batch_atomic_checkpoints_and_isolated_errors(tmp_path, monkeypatch):
    from cspaps.hami_v4 import batch

    monkeypatch.setattr(batch, "OUT", tmp_path)
    monkeypatch.setattr(batch, "ensure_capacity", lambda *a: None)
    samples = [dict(scenario=p) for p in ["S3-P0", "S0-P2", "S5-P3"]]
    samples.insert(1, dict(scenario="S3-P3", pump="fast"))
    previous = []

    def evaluate(cfg, ref, run_id, notify):
        previous.append(len(batch.load_batch("BATCH-demo")["rows"]))
        assert cfg["pump"] == "slow" and ref is None
        return dict(static_mw=300.0, passed=True)

    monkeypatch.setattr(batch, "evaluate", evaluate)
    req = dict(cfg=dict(pump="slow"), profiles=samples)
    initial = deepcopy(req)
    report = batch.perform(req, lambda msg: None, identifier="BATCH-demo")
    assert req == initial and previous == [0, 3]
    assert report == batch.load_batch("BATCH-demo") and report["complete"]
    assert [r["status"] for r in report["rows"]] == ["reviewed", "unassessed", "unassessed", "reviewed"]
    assert all("static_mw" not in r and "passed" not in r for r in report["rows"][1:3])
    root = tmp_path / "batches" / report["id"]
    (root / "afd_comparison.csv").write_text("wrong")
    with pytest.raises(ValueError, match="对照表"):
        batch.load_batch("BATCH-demo")
    report["complete"] = False
    write(root / "result.json", report)
    with pytest.raises(ValueError, match="摘要"):
        batch.load_batch("BATCH-demo")


def test_fixed_old_requires_reference_and_frozen_mirror_signature():
    from cspaps.hami_v4 import batch

    cfg, sc = normalize({})
    for ref in [None, {"id": "V4-1"}, {"id": "V4-1", "sha": ""}]:
        with pytest.raises(ValueError, match="旧镜单"):
            batch.fixed_plan(cfg, sc, ref)
    old = Bag(data=dict(origin="V4", version=VERSION, static={"plan_id": "old"}, input_id="before"))
    with (
        patch.object(batch, "load_scene", return_value=old),
        patch.object(batch, "static_snapshot", return_value=Bag(signature="now")),
    ):
        with pytest.raises(ValueError, match="已变化"):
            batch.fixed_plan(cfg, sc, dict(id="V4-1", sha="frozen"))


def test_web_and_cli_physical_numbers_have_identical_input_digests():
    cli = {"dt": 1.0, "a": 0.0, "beta": 0.0, "initial": "manual", "initial_outlets": [[350.0] * 8] * 2}
    web = dict(cli, dt=1, mean_kw=1000, beta=0, a=0, initial_outlets=[[350] * 8] * 2)
    a, sa = normalize(cli)
    b, sb = normalize(web)
    assert a == b and sa.id == sb.id and digest(a) == digest(b)


def finite_packet_scene(end=60, steering=False):
    base = np.ones(5, dtype=bool)
    pose = np.column_stack((np.arange(5, dtype=float), np.full(5, 200.0)))
    ctrl = [base.copy(), pose.copy(), None]
    if steering:
        ctrl[1][:, 1] += 2
    else:
        ctrl[0][:] = False
    cmds = [
        dict(request=0, start=4, effective=8, ack=8.2, action=1),
        dict(request=5, start=9, effective=13, ack=13.2, action=0),
    ]
    return Bag(
        signature="original",
        data=dict(
            id="V4-case",
            end=end,
            kks=["D", "C", "A", "E", "B"],
            branches={
                "aps": dict(commands=cmds),
                "conservative": dict(commands=cmds),
                "hold": dict(commands=[]),
            },
        ),
        controls=[(base, pose, None), tuple(ctrl)],
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"capacity": 0},
        {"spacing": True},
        {"spacing": 1.5},
        {"extra": -1},
        {"refuse": 14501},
        {"miss_ack": 1},
        {"cap": 2},
        None,
    ],
)
def test_actuation_bounds_reject_ambiguous_values(bad):
    from cspaps.hami_v4.execution import settings

    with pytest.raises(ValueError):
        settings(bad)


@pytest.mark.parametrize("steering", [False, True])
def test_execution_preserves_order_at_each_end_and_serializes_early_restore(steering):
    from cspaps.hami_v4.execution import blocked, queue, settings

    scene = finite_packet_scene(steering=steering)
    cfg = settings(dict(capacity=2, spacing=3, extra=2))
    changes, packets, stats = queue(scene, "aps", cfg, blocked(scene, cfg))
    assert [r.second for r in changes] == [10, 13, 16, 19, 22, 25]
    assert [r["start"] for r in packets] == [6, 9, 12, 15, 18, 21]
    assert [r["first_kks"] for r in packets] == list("ACEECA")
    assert [r["last_kks"] for r in packets] == list("BDEDBA")
    assert stats["max_parallel"] == 4 and stats["moves"] == 10 and stats["unique"] == 5
    assert (stats["worst_latency"], stats["extra_wait"], stats["first_command_last"]) == (20, 12, 16)
    assert not stats["pending"] and stats["missing"] == 0
    assert stats["effective_start"] == 10 and stats["effective_last"] == 25
    assert scene.controls[0][0].all() and (scene.controls[0][1][:, 1] == 200).all()
    assert np.array_equal(changes[-1].pose, scene.controls[0][1]) and changes[-1].on.all()
    if steering:
        assert sum(r["aimed"] for r in packets) == 10
        assert [r.on.sum() for r in changes] == [5] * 6
        assert [(r.pose[:, 1] > 200).sum() for r in changes] == [2, 4, 5, 3, 1, 0]
    else:
        assert [r.on.sum() for r in changes] == [3, 1, 0, 2, 4, 5]
        assert sum(r["removed"] for r in packets) == sum(r["added"] for r in packets) == 5


def test_execution_unknown_ack_is_not_refusal_and_faults_are_physical():
    from cspaps.hami_v4.execution import blocked, queue, settings

    scene = finite_packet_scene()
    cfg = settings(dict(capacity=2, miss_ack=True, refuse=1))
    failed = blocked(scene, cfg)
    assert failed.tolist() == [2]
    first = None
    for branch in ("aps", "conservative"):
        changes, packets, stats = queue(scene, branch, cfg, failed)
        assert packets[0]["ack"] is None and packets[0]["effective"] == 8 and packets[0]["denied"] == [2]
        assert changes[0].on[2] and not changes[0].on[4]
        assert all(r.on[2] for r in changes) and stats["moves"] == 8 and stats["unique"] == 4
        assert stats["missing"] == 1 and stats["rejected"] == 1 and not stats["pending"]
        if first is not None:
            assert first == [r.label for r in changes]
        first = [r.label for r in changes]
    none, no, stat = queue(scene, "hold", cfg, failed)
    assert not none and not no and stat["moves"] == stat["missing"] == 0
    with pytest.raises(ValueError, match="超过"):
        blocked(scene, settings({"refuse": 6}))
    scene.data["branches"]["aps"]["commands"] = []
    with pytest.raises(ValueError, match="没有"):
        blocked(scene, cfg)


def test_execution_pending_packets_never_publish_their_projected_state():
    from cspaps.hami_v4.execution import blocked, queue, settings

    scene = finite_packet_scene(end=10)
    cfg = settings({"capacity": 1, "spacing": 2})
    changes, jobs, stats = queue(scene, "aps", cfg, blocked(scene, cfg))
    assert [c.second for c in changes] == [8, 10]
    assert stats["moves"] == 2 and stats["pending"] and stats["max_parallel"] == 2
    assert jobs[1]["effective"] == 10 and jobs[1]["ack"] is None and jobs[1]["pending"]
    assert all(
        r["effective"] is r["plan"] is r["online"] is None and r["pending"] and not r["applied"]
        for r in jobs[2:]
    )
    assert changes[-1].on.sum() == 3 and not changes[-1].on[2]
    assert not changes[-1].on[4]


def test_execution_result_checks_identity_and_member_ledger(tmp_path, monkeypatch):
    import csv
    import gzip

    from cspaps.hami_v4 import execution

    monkeypatch.setattr(execution, "OUT", tmp_path)
    scene = finite_packet_scene(end=10)
    cfg = execution.settings(dict(capacity=2, refuse=2, miss_ack=True))
    _, packets, stats = execution.queue(scene, "aps", cfg, execution.blocked(scene, cfg))
    sample = dict(branch="aps", dt=0.25, kg=2000.0, thermal_optical=False)
    data = dict(
        branches={"aps": stats},
        params=cfg,
        samples=[sample],
        packets=[dict(branch="aps", **r) for r in packets],
    )
    saved = execution.save_result(scene, data, "EXEC-sample", 1)
    assert saved == execution.load_result("V4-case", "original", "EXEC-sample")
    assert execution.available("V4-case", "original") == [saved]
    with pytest.raises(ValueError, match="归档"):
        execution.load_result("V4-case", "different", "EXEC-sample")
    path = tmp_path / "execution" / "V4-case" / "EXEC-sample" / "members.csv.gz"
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["status"] for r in rows] == [
        "refused",
        "refused",
        "effective",
        "effective",
        "unconfirmed",
        "pending",
        "pending",
        "pending",
    ]
    assert (
        rows[0]["effective_s"] == "" and rows[4]["effective_s"] == "10" and rows[-1]["effective_s"] == ""
    )
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="明细"):
        execution.load_result("V4-case", "original", "EXEC-sample")


@pytest.mark.parametrize(
    "bad",
    [
        dict(pump_period=0.25, dt=1),
        dict(pump_period=1, pump_phase=0.3, dt=0.25),
        dict(pump_period=5, pump_phase=5),
        dict(pump_period=0, pump_phase=1),
        dict(pump_phase=-1),
        dict(pump_period=61),
        dict(pump_period=False),
        dict(pump_period=np.inf),
    ],
)
def test_pump_sampler_invalid_clock(bad):
    with pytest.raises(ValueError):
        normalize(bad)


def test_pump_sampler_inheritance_does_not_change_old_config_digests():
    original = normalize(case("G"))[0]
    assert normalize(dict(original, pump_period=0, pump_phase=0))[0] == original
    assert "pump_period" not in original and "pump_phase" not in original
    fixed = normalize(case("P-025"))[0]
    assert fixed == dict(original, pump_period=0.25, pump_phase=0.0)
    assert digest(fixed) != digest(original)
    assert normalize(case("P-5"))[0] == dict(fixed, pump_period=5.0)
    assert digest(normalize(dict(case("P-5"), pump_period=5, pump_phase=0))[0]) == digest(
        normalize(case("P-5"))[0]
    )


def test_pump_hold_then_transport_delay_with_uncertain_first_target():
    bank = sky_bank(
        pump="custom",
        targets=[[0, 300, 340], [20, 320, 380]],
        up=4,
        down=2,
        pump_delay=3,
        pump_period=5,
        pump_phase=2,
    )
    obs = environment(bank, 20)
    np.testing.assert_array_equal(obs.demand[:2], np.full((2, 2), 426.8))
    np.testing.assert_array_equal(obs.demand[2:7], np.tile([302, 344], (5, 1)))
    np.testing.assert_array_equal(obs.demand[7:12], np.tile([307, 354], (5, 1)))
    np.testing.assert_array_equal(obs.delayed[:5], np.full((5, 2), 426.8))
    np.testing.assert_array_equal(obs.delayed[5:10], obs.demand[2:7])
    np.testing.assert_allclose(obs.flow[5], [426.8, 426.8])
    np.testing.assert_allclose(obs.flow[6], [424.8, 424.8])


def test_refining_heat_clock_preserves_frozen_pump_and_never_uses_future_dni():
    slow = sky_bank(dt=1, early=12, pump_period=5, pump_phase=1)
    fine = sky_bank(dt=0.25, early=12, pump_period=5, pump_phase=1)
    a = environment(slow, 240)
    b = environment(fine, 240)
    for k in ("flow", "demand", "delayed"):
        np.testing.assert_allclose(getattr(a, k), getattr(b, k)[::4], rtol=0, atol=1e-8)
    np.testing.assert_allclose(
        a.midflow[:-1], b.midflow[:-1].reshape(-1, 4, 2).mean(axis=1), atol=1e-8, rtol=0
    )
    seen = environment(slow, 240, issue=75, observed=a)
    a.phase[76:] = np.nan
    a.flow[76:] = np.nan
    masked = environment(slow, 240, issue=75, observed=a)
    np.testing.assert_array_equal(masked.flow, seen.flow)
    np.testing.assert_array_equal(masked.demand[75], masked.demand[71])
    np.testing.assert_allclose(masked.flow[75], a.flow[75])


def test_sampler_annotation_never_moves_to_a_different_trial(tmp_path, monkeypatch):
    from cspaps.hami_v4 import execution

    monkeypatch.setattr(execution, "OUT", tmp_path)
    monkeypatch.setattr(
        execution, "load_result", lambda run, sig, identifier: dict(trial=identifier, seal="first")
    )
    p = tmp_path / "execution" / "V4-case" / "sensitivity.json"
    d = dict(run="V4-case", scene_sha="sig", trials={"x": dict(reference="first", peak=561)})
    write(p, dict(d, seal=digest(d)))
    x, y = execution.available("V4-case", "sig", trial_ids=["x", "y"])
    assert x["pump_study"]["peak"] == 561 and "pump_study" not in y
    with pytest.raises(ValueError):
        execution.available("V4-case", "old", trial_ids=["x"])
    d["trials"]["x"]["reference"] = "other"
    write(p, dict(d, seal=digest(d)))
    with pytest.raises(ValueError):
        execution.available("V4-case", "sig", trial_ids=["x"])


def timing_fixture():
    from cspaps.hami_v4 import execution, paced

    scene = finite_packet_scene(end=120)
    scene.data["cfg"] = dict(dispatch="E1", boost=False, delay=8)
    for c in scene.data["branches"]["aps"]["commands"]:
        c.update(solve_end=c["request"] + 1, verify_end=c["request"] + 1.5, delivered=c["request"] + 2)
    params = execution.settings(dict(capacity=2, spacing=4))
    reference = dict(
        params=params,
        branches={"aps": dict(execution_ok=True)},
        run=scene.data["id"],
        scene_sha=scene.signature,
        trial="EXEC-01",
        seal="parent",
    )
    commands = paced.validate(scene.data, reference)
    switches, jobs, _ = execution.queue(scene, "aps", params, paced.EMPTY)
    phases = paced.patterns(
        commands, params, jobs, [(s.second, a) for s, a in zip(switches, [1, 2, 3, 4, 5, 0], strict=True)]
    )
    return scene, reference, phases, jobs


def test_paced_timings_strict_risk_fifo_ack_and_horizon():
    from cspaps.hami_v4 import execution, paced

    scene, ref, phases, _ = timing_fixture()
    assert phases[0]["ack"] == pytest.approx(16.2)
    assert not list(paced.timings(0, 90, phases, 0, 4, 8))
    assert not list(paced.timings(0, 16, phases, 0, 4, None))
    plans = list(paced.timings(0, 60, phases, 0, 4, 8.01))
    assert [p for p, _ in plans] == [(0,), (0, 30)]
    assert plans[1][1] == [(8, 1), (12, 2), (16, 3), (38, 4), (42, 5), (46, 0)]
    assert [a for a, _ in paced.timings(15, 60, phases, 1, 4, None)] == [(15,), (30,)]
    assert not list(paced.timings(0, 180, phases, 2, 4, None))
    new = paced.retimed(scene, [0, 30])
    sw, _, stat = execution.queue(new, "aps", ref["params"], paced.EMPTY)
    assert stat["moves"] == 10 and [s.second for s in sw] == [8, 12, 16, 38, 42, 46]
    assert scene.data["branches"]["aps"]["commands"][1]["request"] == 5
    assert new.data["branches"]["aps"]["commands"][1]["delivered"] == 32


@pytest.mark.parametrize(
    "reason", ["refuse", "miss_ack", "pending", "boost", "dispatch", "no_restore", "delay", "ack"]
)
def test_pace_rejects_incomplete_pair_and_wrong_scope(reason):
    from cspaps.hami_v4 import paced

    scene, ref, _, _ = timing_fixture()
    if reason in ("refuse", "miss_ack"):
        ref["params"][reason] = 1
    elif reason == "pending":
        ref["branches"]["aps"]["execution_ok"] = False
    elif reason == "no_restore":
        scene.data["branches"]["aps"]["commands"][1]["action"] = 2
    elif reason == "ack":
        scene.data["branches"]["aps"]["commands"][1]["ack"] = 11
    else:
        scene.data["cfg"][reason] = {"dispatch": "all", "boost": True, "delay": 9}[reason]
    with pytest.raises(ValueError):
        paced.validate(scene.data, ref)


@pytest.mark.parametrize("mode", ["clear", "fault", "slow", "equal"])
def test_only_present_release_implemented_and_timeout_keeps_full_clock(mode, monkeypatch):
    from cspaps.hami_v4 import paced

    _, _, phases, _ = timing_fixture()
    observed = object()
    issues = []

    def environment(bank, end, *, issue, observed):
        issues.append(issue)
        assert end == issue + 180
        return issue

    class W:
        def __init__(self, models, obs, now, initial, events, env, end):
            assert obs is observed and now == env and end == now + 180
            self.now = now
            self.valid = True
            self.current = next((a for t, a in reversed(events) if t <= now), 0)
            self.past = list(events)

        def predict(self, events, *, details=False):
            assert all(t > self.now for t, _ in events)
            passed = mode == "clear" or bool(events or self.past)
            # At t=0 the best feasible forecast starts later. A new observation
            # at 15 s requires a fresh decision. No committed future return.
            energy = 10.0
            if events and mode != "equal":
                energy += int(events[0][0] == 23) + int(events[-1][1] == 0)
                energy += int(self.now < 45 and events[-1][0] == 76)
                # The later forecast now favours a 45 s request over the initially
                # predicted 60 s return. A controller that precommits would miss it.
                energy += int(self.now >= 45 and events[0][0] == 53)
            return Bag(
                summary=dict(
                    passed=passed,
                    valid=True,
                    first=None if passed else 30,
                    energy=energy,
                    min_left=4 if passed else -1,
                    peak_a=551,
                    peak_b=544,
                )
            )

    monkeypatch.setattr(paced, "Window", W)
    monkeypatch.setattr(paced, "environment", environment)
    if mode == "slow":
        ticks = iter(range(10000))
        monkeypatch.setattr(paced, "time", Bag(perf_counter=lambda: next(ticks)))
    cfg = dict(tail=90, guard_inventory=False, timeout=0.01 if mode == "slow" else 1.0)
    requests, events, decisions, candidates = paced.dispatch(
        Bag(cfg=cfg), observed, None, phases, 4, lambda _: None
    )
    assert issues == list(range(0, 90, 15))
    assert [d["issue"] for d in decisions if d["issued"]] == requests
    if mode == "clear":
        assert not requests and all(c["kind"] == "hold" and c["selected"] for c in candidates)
    elif mode == "slow":
        assert not requests and all(d["timeout"] and not d["issued"] for d in decisions)
        assert not any(r["selected"] for r in candidates)
    elif mode == "equal":
        assert requests == [15] and len(events) == 3
    else:
        assert decisions[0]["selected_request"] == 15 and not decisions[0]["issued"]
        assert decisions[1]["selected_return"] == 60
        assert decisions[2]["waiting"] and decisions[2]["pending"] == 1
        assert requests == [15, 45] and events[-1] == (61, 0)
        assert max(t for t, _ in events) < 90


def test_paced_pair_pins_exact_history_outside_latest_and_validates_ledger(tmp_path, monkeypatch):
    from cspaps.hami_v4 import execution, paced

    scene, ref, _, jobs = timing_fixture()
    for module in (execution, paced):
        monkeypatch.setattr(module, "OUT", tmp_path)
    packets = [dict(branch="aps", **p) for p in jobs]
    graph = dict(kg=2000, before=dict(t=[0, 1], gap=[4, 5]), after=dict(t=[0, 1], gap=[4, 7]))
    data = dict(params=ref["params"], packets=packets, samples=[dict(kg=2000)], branches=ref["branches"])
    ref = execution.save_result(scene, data, "EXEC-01", 1)
    execution.save_result(scene, data, "EXEC-02", 1)
    result = dict(
        params=ref["params"],
        reference=ref["seal"],
        graph=graph,
        decisions=[dict(issue=0)],
        candidates=[dict(passed=True)],
        packets=packets,
        samples=[dict(kg=2000)],
        dt=0.25,
    )
    saved = paced.save(scene, ref, result, "PACE-01", 1)
    latest = paced.save(scene, ref, result, "PACE-02", 2)
    assert paced.load_paced(ref) == latest and latest["seal"] != saved["seal"]
    a, b = execution.available(
        "V4-case", scene.signature, limit=1, focus="EXEC-01", pace_ids={"EXEC-01": "PACE-01"}
    )
    assert a["trial"] == "EXEC-02" and b["paced"] == saved
    assert (
        "paced"
        not in execution.available("V4-case", scene.signature, trial_ids=["EXEC-01"], pace_ids={})[0]
    )
    with pytest.raises(ValueError):
        execution.available(
            "V4-case", scene.signature, trial_ids=["EXEC-02"], pace_ids={"EXEC-01": "PACE-01"}
        )
    with pytest.raises(ValueError):
        paced.load_paced(dict(ref, seal="other"), "PACE-01")
    (paced.directory("V4-case", "EXEC-01") / "PACE-01" / "members.csv.gz").write_bytes(b"bad")
    with pytest.raises(ValueError):
        paced.load_paced(ref, "PACE-01")
    assert paced.load_paced(ref) == latest


def test_sparse_paced_heat_slice_preserves_physical_phase_and_shared_pose():
    data = tiny_scene()
    data.update(
        pacing=dict(source="V4-parent"),
        knots=[0.0, 80.0, 160.0],
        trans=encoded([[1.0, 1.0], [0.9, 0.8], [0.4, 0.2]]),
    )
    data["controls"]["0"]["q"] = encoded(np.arange(48).reshape(3, 16))
    c = data["controls"]["1"]
    c.update(q_first=1, shared_pose=True)
    del c["pose"]
    scene = Scene(data)
    z = scene.frame("aps", 83)
    assert np.allclose(z["fd"], 50.0 - 25.0 * 3 / 80) and int(z["mask"].sum()) == 1
    assert np.array_equal(z["pose"], scene.controls[0][1])
    assert int(scene.frame("aps", 83, "before")["mask"].sum()) == 2
    with pytest.raises(ValueError, match="天气相位"):
        scene.at(dict(z["record"], phase=78))
    c["q_first"] = 2
    with pytest.raises(ValueError, match="天气区间"):
        Scene(data)
    c["q_first"] = 1
    del data["pacing"]
    with pytest.raises(ValueError, match="分批基准"):
        Scene(data)


def test_timed_story_uses_fourth_branch_at_identical_simulation_seconds():
    from cspaps.hami_v4.refine import aggregate

    d = tiny_scene()
    d["pacing"] = dict(source="V4-parent")
    a = d["branches"]["aps"]
    a["commands"] = [
        dict(request=75, effective=83, group=1, action=1),
        dict(request=150, effective=158, group=2, action=0),
    ]
    fixed = deepcopy(a)
    fixed["branch"] = "fixed"
    fixed["commands"][0].update(request=90, effective=98)
    fixed["summary"].update(peak_a=565.2, peak_b=544.0, peak_a_s=148.5, peak_b_s=145.0)
    d["branches"]["fixed"] = fixed
    scene = Scene(d, "scene-hash")
    cfg = movie.check_options(scene, dict(style="story", duration=4, width=640, fps=12))
    shots = frames(scene, cfg)
    p = [r for r in shots if "reference" in r]
    assert len(p) == 12
    for r in p:
        other = shots[r["reference"] - 1]
        assert other["branch"] == "fixed"
        assert all(
            other[k] == r[k] for k in ["eye", "target", "video_frame", "requested_s", "sim_s", "sha"]
        )
    checks = [
        dict(
            branch=k,
            passed=k != "fixed",
            nominal=True,
            peak_a=565.2 if k == "fixed" else 550.0,
            peak_b=544.0,
            min_left=2.0,
        )
        for k in ("hold", "conservative", "fixed", "aps")
    ]
    summary = aggregate(checks, True)
    assert summary["aps"]["passed"] and not summary["fixed"]["passed"]
    with pytest.raises(ValueError):
        aggregate(checks[1:], True)
    with pytest.raises(ValueError):
        aggregate(checks + [dict(checks[1], branch="extra")], True)


def test_render_worker_pool_respects_cpu_ram_load_and_manual_caps(monkeypatch):
    cpu, video = resources.pools(list(range(24)))
    assert cpu == list(range(8)) and video == list(range(8, 14))
    assert set(cpu).isdisjoint(video)
    assert resources.pools([20]) == ([20], [20])
    monkeypatch.setattr(resources, "load_slots", lambda: 20)
    monkeypatch.setenv("HAMI_V4_RENDER_WORKERS", "14")
    assert resources.render_capacity(video, 256, 225) == 8
    assert resources.render_capacity(video, 56, 26) == 3
    assert resources.render_capacity(video, 56, 18) == 1
    assert resources.render_capacity(video, None, None) == 1
    with pytest.raises(MemoryError):
        resources.render_capacity(video, 56, 17.9999)
    monkeypatch.setenv("HAMI_V4_RENDER_WORKERS", "2")
    assert resources.render_capacity(video, 256, 225) == 2
    monkeypatch.setattr(resources, "load_slots", lambda: 1)
    assert resources.render_capacity(video, 256, 225) == 1


def test_render_detection_skips_unknown_gpus_and_honors_visibility(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,3,7")
    with patch.object(
        movie.subprocess, "run", return_value=Bag(stdout="[[0,6123456789],[2,12123456789]]")
    ):
        assert movie.gpu_list() == ["7", "5"]
    with patch.object(movie.subprocess, "run", side_effect=OSError):
        assert movie.gpu_list() == []
    with patch.object(movie.subprocess, "run", return_value=Bag(stdout="unknown")):
        assert movie.gpu_list() == []


def test_memory_throttle_and_hard_limits_for_nested_cgroups(monkeypatch, tmp_path):
    from pathlib import Path

    def put(name, text):
        p = tmp_path / name.lstrip("/")
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_text(str(text))

    put("/proc/self/cgroup", "0::/test/team\n")
    put("/proc/meminfo", "MemTotal: 268435456 kB\nMemAvailable: 209715200 kB\n")
    group = "/sys/fs/cgroup/test"
    put(group + "/memory.max", 64 * 2**30)
    put(group + "/memory.high", 56 * 2**30)
    put(group + "/memory.current", 36 * 2**30)
    put(group + "/team/memory.max", 52 * 2**30)
    put(group + "/team/memory.high", "max")
    put(group + "/team/memory.current", 20 * 2**30)
    monkeypatch.setattr(resources, "Path", lambda s: Path(tmp_path) / s.lstrip("/"))
    assert resources.memory_budget() == (52.0, 20.0)
    put(group + "/team/memory.high", 32 * 2**30)
    assert resources.memory_budget() == (32.0, 12.0)
    assert resources.reserve_gib(32) == 8 and resources.reserve_gib(256) == 24


def test_review_survives_sorted_json_for_three_and_four_branches():
    from cspaps.hami_v4 import refine

    for modes in [refine.TRACKS, ("hold", "conservative", "fixed", "aps")]:
        data = dict(
            id="R",
            files={"scene.json": "sig"},
            scenario_id="A",
            summary={
                k: dict(
                    passed=k != "hold",
                    valid=True,
                    mean_online=80,
                    min_online=70,
                    changed=15,
                    energy=7.0,
                    gain_mwh=0.75 if k == "aps" else None,
                )
                for k in modes
            },
        )

        def stat(k):
            return dict(
                passed=k != "hold",
                samples=5,
                failed_count=int(k == "hold"),
                all_inventory=k != "hold",
                peak_c=570 if k == "hold" else 564,
                min_left=1.0,
            )

        result = dict(
            guard=False, inventory=2000, steps=[1], seal="x", stats={k: stat(k) for k in sorted(modes)}
        )
        with patch.object(refine, "saved", return_value=result):
            summary = refine.reviewed(data)["outcomes"]
            assert tuple(row["branch"] for row in summary) == modes
            assert [r["branch"] for r in summary if r["gain_mwh_th"] is not None] == ["aps"]
            assert summary[0]["peak_c"] == 570 and not summary[0]["passed"]
            result["stats"].pop("conservative")
            with pytest.raises(ValueError, match="分支"):
                refine.reviewed(data)


def test_spherical_mirror_path_preserves_ideal_pointing_and_is_reversible():
    from cspaps.hami_v4.slew import quintic, unit, mirror_path, normals, intercept

    xyz = np.array([[85.0, 412.0, 3.0], [150.0, 640.0, 5.0]])
    sun = unit(np.array([0.15, -0.30, 0.94]))
    a, b = [np.array([[11.0, z], [12.0, z]]) for z in (196.5, 206.0)]
    radius = 7.075
    start, end = [normals(xyz, q, sun, radius) for q in [a, b]]
    np.testing.assert_allclose(intercept(xyz, start, sun, radius), a, rtol=0, atol=2e-10)
    np.testing.assert_allclose(intercept(xyz, end, sun, radius), b, rtol=0, atol=2e-10)
    np.testing.assert_allclose(quintic(np.array([-1.0, 0.0, 0.5, 1.0, 2.0])), [0.0, 0.0, 0.5, 1.0, 1.0])
    for u in np.linspace(0, 1, 65):
        moving = mirror_path(start, end, u)
        np.testing.assert_allclose(np.linalg.norm(moving, axis=1), 1.0, atol=1.0e-13)
        np.testing.assert_allclose(moving, mirror_path(end, start, 1 - u), atol=1.0e-13)
        actual = intercept(xyz, moving, sun, radius)
        np.testing.assert_allclose(normals(xyz, actual, sun, radius), moving, atol=1.0e-13)
    np.testing.assert_allclose(mirror_path(start, end, 0.5), unit(start + end), atol=1.0e-13)
    np.testing.assert_allclose(mirror_path(start, start, 0.6), start, atol=1.0e-13)
    with pytest.raises(ValueError):
        mirror_path(start, -start, 0.2)
    with pytest.raises(ValueError):
        intercept(xyz, -start, sun, radius)
    with pytest.raises(ValueError):
        intercept(xyz, np.array([sun, sun]), sun, radius)
    with pytest.raises(ValueError):
        unit(np.zeros(3))


def continuous_source():
    d = tiny_scene()
    bank = Bag(cfg={"delay": 8}, labels=["base", "aim"])
    a = d["branches"]["aps"]
    a["commands"] = [
        dict(effect(bank, t, k), before=1 - k, added=0, removed=0, aimed=1)
        for t, k in [(75, 1), (150, 0)]
    ]
    d["controls"]["1"].update(
        count=2, on=d["controls"]["0"]["on"], pose=encoded([[11.0, 206.0], [34.0, 201.0]])
    )
    return d


@pytest.mark.parametrize(
    "fault", ["ack", "clock", "reverse", "short", "less", "foreign", "removed", "wrong_before", "double"]
)
def test_slew_only_accepts_confirmed_equal_length_e1_round_trip(fault):
    from cspaps.hami_v4.slew import eligible, direction

    d = continuous_source()
    assert eligible(Scene(d)).tolist() == [0]
    c = d["branches"]["aps"]["commands"]
    assert [direction(t, c) for t in [0, 81, 84, 156, 160]] == [
        (0, 0),
        (0, 0.5),
        (0, 1),
        (1, 0.5),
        (1, 0),
    ]
    if fault == "ack":
        c[0]["ack"] = 151
    if fault == "clock":
        c[1]["verify_end"] = None
    if fault == "reverse":
        c[1]["delivered"] = 152
    if fault == "short":
        c[0]["effective"] = 79.25
    if fault == "less":
        c[0]["start"] = 79.1
    if fault == "wrong_before":
        c[1]["before"] = 0
    if fault == "removed":
        c[0]["removed"] = 1
    if fault == "foreign":
        d["sectors"] = encoded([1, 1], "u1")
    if fault == "double":
        c.append(c[0])
    with pytest.raises(ValueError):
        eligible(Scene(d))


def test_motion_patches_and_cropped_heatmaps_keep_other_mirrors_and_kks():
    d = continuous_source()
    d["motion"] = {"indices": [0], "kks": ["K1"]}
    d["knots"] = [0.0, 80.0, 360.0]
    d["trans"] = encoded([[1.0, 1.0], [0.75, 1.0], [0.5, 0.0]])
    d["controls"]["0"]["q"] = encoded([[100.0] * 16, [50.0] * 16, [75.0] * 16])
    c = d["controls"]["1"]
    c.update(motion_patch=True, pose=encoded([[11.0, 201.25]]), q_first=1)
    scene = Scene(d, "X")
    moving = scene.frame("aps", 83.0)
    np.testing.assert_array_equal(moving["pose"], [[11.0, 201.25], [34.0, 201.0]])
    np.testing.assert_array_equal(
        scene.frame("aps", 83.0, "before")["pose"], [[11.0, 196.0], [34.0, 201.0]]
    )
    np.testing.assert_allclose(moving["fd"], 50.0 - 25.0 * 3 / 280)
    for broken in [dict(kks=["K2"]), dict(indices=[0, 0], kks=["K1", "K1"]), dict(indices=[3])]:
        with pytest.raises(ValueError):
            Scene(dict(d, motion={**d["motion"], **broken}))
    c["q_first"] = 0
    with pytest.raises(ValueError, match="天气相位"):
        Scene(d)
    c["q_first"] = 1
    c["count"] = 1
    c["on"] = encoded([1, 0], "u1")
    with pytest.raises(ValueError, match="运动补丁"):
        Scene(d)


def test_motion_story_uses_actual_centers_and_camera_projection():
    from cspaps.hami_v4.compose import camera_pixel
    from cspaps.hami_v4.shots import MotionWitness

    d = continuous_source()
    a = d["branches"]["aps"]
    d["motion"] = dict(indices=[0], kks=["K1"])
    a["summary"].update(tight_s=83)
    for r in a["frames"]:
        r["tight"] = None
    a["frames"][2].update(
        tight=dict(panel=0, cell=0, z_m=201.0, az_deg=11.0, grid="16×1"), spot_l=1000.0, spot_q=None
    )
    d["branches"]["fixed"] = deepcopy(a)
    d["branches"]["fixed"]["branch"] = "fixed"
    d["controls"]["0"].update(power=encoded([1000.0, 2000.0]), sigma=encoded([1.0, 1.0]))
    d["controls"]["1"].update(
        motion_patch=True, pose=encoded([[11.0, 201.0]]), power=encoded([900.0]), sigma=encoded([0.8])
    )
    scene = Scene(d, "xy")
    trial = MotionWitness(scene)
    np.testing.assert_allclose(trial.beam(1, "power"), [900.0, 2000.0])
    sample = trial.read(scene.frame("aps", 83), 0)
    assert sample["center_z"] == 201.0 and sample["cell_group"] > 0
    assert sample["cell_margin"] == pytest.approx(950.0 - sample["cell_fd"])
    cfg = movie.check_options(scene, dict(style="story", duration=4, width=1920, fps=12, samples=64))
    shot = frames(scene, cfg)
    assert len(shot) == 60 and all(x["focus"] == 0 for x in shot)
    assert [x["branch"] for x in shot[48:]] == ["fixed"] * 12
    row = dict(eye=[0, 10, 0], target=[0, 0, 0], center_xyz=[0, 0, 0], fov=90)
    assert camera_pixel(row) == pytest.approx((960, 540))
    assert camera_pixel(dict(row, center_xyz=[0, 20, 0])) is None
    assert camera_pixel(dict(row, target=[0, 10, 0])) is None
    assert camera_pixel(dict(row, target=[0, 10, 1])) is None


def test_movie_clock_is_bound_and_reference_frames_cannot_be_mixed(tmp_path, monkeypatch):
    scene = Scene(tiny_scene(), "abc")
    cfg = movie.check_options(scene, dict(style="story", duration=4, fps=12))
    stamp = frames(scene, cfg)
    clockfile = tmp_path / "clock.json"
    write(clockfile, stamp)
    state = dict(
        status="完成",
        fps=12,
        duration=4,
        sha="abc",
        branch="aps",
        clock_sha256=movie.signature(clockfile),
    )
    monkeypatch.setattr(movie, "path_for", lambda *_: tmp_path)
    monkeypatch.setattr(movie, "details", lambda *_: state)
    clock = movie.playback("V4-tiny", "job")
    assert len(clock["frames"]) == 48 and sum("reference" in r for r in clock["frames"]) == 12
    for fault in ["sha", "camera", "missing", "time", "ref", "checksum"]:
        rows = deepcopy(stamp)
        if fault == "sha":
            rows[-1]["sha"] = "other"
        if fault == "camera":
            rows[-1]["eye"] = [9, 8, 7]
        if fault == "missing":
            rows.pop()
        if fault == "time":
            rows[7]["video_s"] = 0
        if fault == "ref":
            next(r for r in rows if "reference" in r)["reference"] = 1
        if fault == "checksum":
            rows[-1]["action"] = 7
        write(clockfile, rows)
        if fault != "checksum":
            state["clock_sha256"] = movie.signature(clockfile)
        with pytest.raises(ValueError):
            movie.playback("V4-tiny", "job")


def test_sibling_studio_is_read_only_and_requires_pinned_scene(tmp_path, monkeypatch):
    root, studio = tmp_path / "source", tmp_path / "Hami-APS-V4-studio"
    release = root / "cases/hami_v4"
    release.mkdir(parents=True)
    clip = studio / "M"
    clip.mkdir(parents=True)
    run, job = "V4M-fixture", "FILM-test"
    write(release / "release.json", {"films": {"M": job}})
    source = root / "results" / "runs" / run
    source.mkdir(parents=True)
    monkeypatch.setattr(movie, "ROOT", root)
    monkeypatch.setattr(movie, "OUT", root / "results")
    monkeypatch.setattr(movie, "folder_for", lambda k: source)
    monkeypatch.setenv("HAMI_STUDIO_KIT", str(studio))
    draft = {"id": run, "sha": "alpha"}
    stamp = dict(id=job, run=run, status="完成", sha="alpha", task=digest(draft), files={})
    write(clip / "task.json", draft)
    media = clip / "show.mp4"
    media.write_bytes(b"fixture")
    stamp["files"]["show.mp4"] = movie.signature(media)
    write(clip / "status.json", stamp)
    write(
        studio / "studio.json",
        {"runs": {run: dict(name="M", film=job, status_sha256=movie.signature(clip / "status.json"))}},
    )
    write(source / "manifest.json", dict(id=run, files={"scene.json": "alpha"}))
    assert movie.films(run)[0]["studio"]
    assert movie.asset(run, job, "show.mp4") == media
    assert movie.films("V4M-another") == []
    with pytest.raises(ValueError):
        movie.pause({"id": run, "film": job})
    assert not (clip / ".pause").exists()
    media.write_bytes(b"changed")
    with pytest.raises(ValueError, match="摘要不匹配"):
        movie.asset(run, job, "show.mp4")
    write(source / "manifest.json", dict(id=run, files={"scene.json": "different"}))
    assert not movie.films(run)
    write(source / "manifest.json", dict(id=run, files={"scene.json": "alpha"}))
    movie.path_for(run, job).mkdir(parents=True)
    assert not movie.films(run)
    assert movie.media_folder(run, job) != clip
    write(clip / "status.json", dict(stamp, status="失败"))
    assert movie.studio_clip(run) is None
