"""The scene, forecast, time series, control mask and panel profile must agree."""
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from cspaps.hami_v4.exchange import decoded
from cspaps.hami_v4.sky import transmission
from cspaps.hami_v5 import catalog, ground
from cspaps.hami_v5.forecast import Forecast, PREVIEWS
from cspaps.hami_v5.model import DayModel, SAMPLE


def _grid(g):
    if "constant" in g:
        return np.full((g["size"], g["size"]), g["constant"])
    return decoded(g["raster"], "<u2").reshape(g["size"], g["size"]) * g["scale"]


def test_grid_enu_north_at_top_and_multiplicative_cloud_edges():
    # One NE shadow and one SW shadow, with overlap only at the second knot.
    clouds = [[[350, 1150, 210, .8]], [[-650, -400, 310, .65], [-510, -380, 290, .38]]]
    phase = .34
    g = ground.surface(840., clouds, phase)
    values = _grid(g)
    assert values.shape == (201, 201)
    assert g["step"] == 10 and g["northUp"] and g["bounds"] == [-1000, -620, 1000, 1380]
    assert g["unit"] == "W/m²"
    assert values[23, 135] < values[-24, 135] == 840
    assert values[178, 35] < values[22, 35] == 840
    x, y = np.meshgrid(np.linspace(-1000, 1000, 201), np.linspace(1380, -620, 201))
    t0, t1 = transmission(np.column_stack([x.ravel(), y.ravel()]), clouds)
    expected = 840 * (t0 + phase * (t1 - t0))
    np.testing.assert_allclose(values.ravel(), expected, atol=.050001, rtol=0)
    np.testing.assert_array_equal(values[::4, ::4], _grid(ground.surface(840., clouds, phase, stride=4)))


def test_clear_and_night_are_constant_with_or_without_mirrors():
    tr = np.ones(16)
    on = np.zeros(16, bool)
    g = ground.distribution(810.25, tr, [[], []], 0., np.arange(16), on)
    assert g["mean"] == g["minimum"] == g["maximum"] == g["constant"] == 810.25
    assert g["shaded"] == g["shadedActive"] == 0 and "raster" not in g
    night = ground.distribution(0, tr*.4, [[[0, 0, 800, .6]], []], 0., np.arange(16), on)
    assert night["constant"] == night["mean"] == night["shaded"] == 0
    json.dumps(night, allow_nan=False)


@pytest.mark.parametrize("heading,dx,dy", [(0, 0, 1), (90, 1, 0), (180, 0, -1), (270, -1, 0)])
def test_cloud_placement_is_the_initial_enu_centre_and_bearing_is_clockwise(heading, dx, dy):
    from cspaps.hami_v4.sky import make_sky

    origin = np.array([-215., 578.])
    cfg = dict(weather="custom", tail=360, early=0, lookahead=0,
               cloud=dict(x=origin[0], y=origin[1], speed=9, heading=heading, radius=410, depth=.9))
    sky = make_sky(NS(model=NS(field=NS(xyz=np.zeros((1, 3))))), cfg)
    assert sky.cells[0][0][3] == 0.
    for sec in (0, 30, 60, 120, 180):
        idx, phase = sky.interval(sec)
        first, second = (np.array(sky.cells[j][0]) for j in (idx, idx+1))
        center = (first + phase * (second-first))[:2]
        np.testing.assert_allclose(center, origin + np.array([dx, dy]) * 9 * sec, atol=1.e-10)
        if sec:
            assert first[2:].tolist() == [410., .9] and second[2:].tolist() == [410., .9]


@pytest.mark.parametrize("code,at", [("A", 60), ("B", 75), ("B", 104), ("SIM-BROKEN", 91.25),
                                    ("SIM-WIDE", 56), ("SIM-LOCAL", 86), ("M", 142.28125)])
@pytest.mark.hami_archive
def test_each_archive_uses_its_physical_clock_and_all_engineering_positions(code, at):
    archive = catalog.scene(code)
    raw = catalog.frame(code, "aps", at)
    g = raw["ground"]
    r = archive.frame("aps", at)
    xyz = archive.xyz[:, :2]
    w, s, e, n = g["bounds"]
    assert np.all(xyz.min(axis=0) > [w, s]) and np.all(xyz.max(axis=0) < [e, n])
    assert len(xyz) == sum(g["sectorCount"]) == g["count"] == 14500
    assert np.isclose(g["minimum"], r["dni"].min()) and np.isclose(g["maximum"], r["dni"].max())
    for idx in range(16):
        take = archive.sector == idx
        assert g["sectorCount"][idx] == int(take.sum())
        assert g["sectorMean"][idx] == pytest.approx(r["dni"][take].mean())
    assert g["shadedActive"] == int(((r["tau"] < .95) & r["mask"]).sum())
    assert g["shaded"] == int((r["tau"] < .95).sum())
    point = next(row for row in catalog.timeline(code, "aps")["rows"] if row["t"] == raw["at"])
    assert point["dni"] == pytest.approx(g["mean"])
    a, b = transmission(ground.XY, raw["clouds"])
    np.testing.assert_allclose(_grid(g).ravel(), (a+raw["phase"]*(b-a))*g["clear"], atol=.050001)
    json.dumps(raw, allow_nan=False)


@pytest.mark.hami_archive
def test_clouds_do_not_move_when_mirrors_are_removed():
    rows = [catalog.frame("B", mode, 83, side) for mode, side in
            (("aps", "before"), ("aps", "after"), ("conservative", "after"), ("hold", "after"))]
    first = rows[0]
    assert first["online"] - rows[1]["online"] == 125
    assert len(set(row["online"] for row in rows)) == 3
    for row in rows[1:]:
        for key in ("raster", "mean", "maximum", "minimum", "shaded", "sectorMean"):
            assert row["ground"][key] == first["ground"][key]
    assert rows[1]["fd"] != first["fd"]
    assert rows[2]["ground"]["shadedActive"] < first["ground"]["shadedActive"]


@pytest.mark.parametrize("code", ["B", "EARLY", *(pytest.param(k,marks=pytest.mark.hami_archive)
                          for k in ("M", "SIM-CLEAR", "SIM-WIDE", "SIM-BROKEN"))])
def test_sector_history_matches_weather_and_thumbnail_frame_clock(code):
    data = catalog.info(code)
    record = data["groundHistory"]
    assert record["basis"] == "all_positions" and record["unit"] == "W/m²"
    assert record["names"] == data["geometry"]["panels"]
    clock = record["time"]
    assert clock[0] == data["start"] and clock[-1] == data["end"] and np.all(np.diff(clock) > 0)
    means = decoded(record["sectorMean"], "<f4").reshape(16, len(clock))
    for tile in data["groundStrip"]:
        current = catalog.frame(code, "aps", tile["at"])
        assert current["at"] == tile["at"]
        g = current["ground"]
        np.testing.assert_allclose(means[:, clock.index(tile["at"])], g["sectorMean"], atol=.0001)
        assert tile["mean"] == pytest.approx(g["mean"])
        np.testing.assert_array_equal(_grid(g)[::4, ::4], _grid(tile))


@pytest.mark.hami_archive
def test_early_clearing_replays_six_seconds_and_frozen_action_trial():
    info = catalog.info("EARLY")
    assert info["operation"]["early"] == 6
    assert 106 in [r["at"] for r in info["groundStrip"]]
    assert catalog.frame("EARLY", "fixed", 105)["ground"]["mean"] < 800
    assert catalog.frame("EARLY", "fixed", 106)["ground"]["constant"] == 800
    assert catalog.frame("B", "aps", 106)["ground"]["mean"] < 800
    fixed, aps = [catalog.frame("EARLY", mode, t) for mode, t in (("fixed", 157), ("aps", 158))]
    assert fixed["archived"]["c"]["temp"][0][-1] == pytest.approx(566.442349)
    assert aps["archived"]["c"]["temp"][0][-1] == pytest.approx(564.974153)
    assert [(d["play"]["branch"], d["play"]["time"]) for d in catalog.lessons()["EARLY"]["steps"]] == [
        ("fixed", 157), ("aps", 158)]


def test_future_map_uses_forecast_weather_not_unobserved_early_edge():
    model = DayModel()
    start = model.start if SAMPLE else 13*3600 + 42*60
    weather = model.weather({"weather": "break", "pump": "slow", "early": 6}, since=start)
    issue = start + 46
    times = issue + np.asarray(PREVIEWS)
    ctrl = model.target(issue)
    optical = [model.optical(t, ctrl, weather, issue=issue) for t in times]
    trial = NS(ts=issue + np.arange(181), knots=times, optics=optical, valid=True,
               temp=np.full((181, 2, 8), 440.), flow=np.full((181, 2), 380.))
    solver = object.__new__(Forecast)
    solver.m = model
    preview = solver.preview(trial, 60)
    observed = model.optical(issue + 60, ctrl, weather)
    actual = model.view(observed, trial.temp[60], trial.flow[60])
    assert actual["ground"]["constant"] == pytest.approx(observed.dni)
    assert preview["ground"]["mean"] < observed.dni - 15.
    assert preview["ground"]["shadedActive"] > 0
    assert preview["panelState"]["E1"]["flow"] == 380.
    assert [tile["offset"] for tile in preview["groundStrip"]] == list(PREVIEWS)
    for op, tile in zip(optical, preview["groundStrip"]):
        assert tile["mean"] == pytest.approx(op.transmission.mean()*op.dni)
        assert tile["simAt"] == model.civil(op.seconds)
    np.testing.assert_array_equal(_grid(preview["ground"])[::4, ::4], _grid(preview["groundStrip"][2]))
    assert preview["groundStrip"][-1]["mean"] == pytest.approx(optical[-1].dni)
    with pytest.raises(ValueError):
        solver.preview(trial, 10)


@pytest.mark.hami_archive
def test_blender_weather_is_bound_to_the_same_advanced_clock_and_verified_run():
    from cspaps.hami_v5 import film_dni

    scene = catalog.scene("EARLY")
    for t in (96, 105, 106):
        raw = catalog.frame("EARLY", "fixed", t)
        record = scene.frame("fixed", t)["record"]
        row = dict(run_id=raw["run"], sha=scene.signature, branch="fixed", sim_s=t,
                   action=record["action"], phase=record["phase"], online=raw["online"])
        ground_frame = film_dni.weather_frame(scene, row)
        assert ground_frame == raw["ground"]
        assert film_dni.map_image(scene, ground_frame, 214).size == (214, 214)
        for changed in (dict(sha="not-the-same-run"), dict(phase=record["phase"]+1), dict(online=0)):
            with pytest.raises(ValueError):
                film_dni.weather_frame(scene, dict(row, **changed))


def test_web_and_engineering_film_share_dni_and_flux_palettes():
    import re
    from pathlib import Path

    from cspaps.hami_v5 import film_dni

    web = Path(__file__).resolve().parents[1]/"src/cspaps/data/twin5"
    palette = json.loads((web/"scales.json").read_text())
    assert "const {ramps,scales}=HamiColorBook" in (web/"scene5.js").read_text()
    for key, colors, limit in (("dni", film_dni.STOPS, film_dni.MAX_DNI),
                               ("fd", film_dni.FD_STOPS, film_dni.MAX_FD)):
        assert palette["ramps"][key] == colors
        assert palette["scales"][key] == [0,limit]
    assert film_dni.rgb("margin",[-50,-10,0,20,70,137.5,200]).tolist() == [
        [174,17,53],[255,76,78],[255,201,101],[150,233,200],[30,187,190],[28,104,161],[15,47,83]]
    assert film_dni.rgb("margin",np.nan).tolist()==palette["missing"]


def test_receiver_film_preserves_east_to_west_panel_order_and_elevation():
    from cspaps.hami_v5 import film_dni

    grid = (4, 16)
    fd = np.arange(64, dtype=float).reshape(grid) * 20
    img = np.asarray(film_dni.flux_image(fd, grid, 16))
    assert img.shape == (4, 16, 3)
    assert np.array_equal(img[0, -1], film_dni.FD_LUT[-1])
    assert np.array_equal(img[-1, 0], film_dni.FD_LUT[0])
    np.testing.assert_array_equal(img, film_dni.FD_LUT[np.minimum(fd[::-1], 1100).astype(int)])
    for invalid in (np.nan, np.inf, -1):
        fd[0, 0] = invalid
        with pytest.raises(ValueError, match="热流"):
            film_dni.flux_image(fd, grid, 16)


@pytest.mark.hami_archive
def test_film_identifies_requests_effect_and_only_compares_feasible_runs():
    from cspaps.hami_v5.film_dni import _headline

    b, wide = (catalog.scene(k).data for k in ("B", "SIM-WIDE"))
    def message(t, data=b):
        return " ".join(_headline(data, dict(branch="aps", sim_s=t)))
    assert "撤出" not in message(74)
    assert "撤出 125 面" in message(75) and "预计 83 s 生效" in message(75)
    assert "已模拟生效" not in message(82.99)
    assert "83 s 已模拟生效" in message(83)
    assert "回投 125 面" in message(150) and "预计 158 s 生效" in message(150)
    assert "158 s 已模拟生效" in message(158)
    assert "360 s 复盘" in message(168) and "+633 面" in message(168) and "+0.5237 MWh(th)" in message(168)
    assert not wide["branches"]["conservative"]["summary"]["passed"]
    assert "MWh" not in message(360, wide) and "均通过" not in message(360, wide)


def test_recorded_dni_requires_matching_source_sample_and_uses_recorded_weather():
    from cspaps.hami_v5.film_dni import weather_frame

    cells = [[[210, 400, 300, .5]], [[240, 420, 300, .8]]]
    record = dict(t=2, phase=2, action=2, scene="VTEST-00000101")
    mask = np.ones(16, bool)
    tau = np.linspace(.3, 1., 16)
    frame = dict(record=record, mask=mask, tau=tau)
    scene = NS(data=dict(id="clip", weatherStates={2: (cells, .25)}), signature="sig",
               sector=np.arange(16), frame=lambda *args: frame, dni_for=lambda i: 789.+i)
    row = dict(run_id="clip", sha="sig", branch="recorded", sim_s=2, action=2, phase=2,
               online=16, sample_id=record["scene"])
    assert weather_frame(scene, row) == ground.distribution(791., tau, cells, .25, scene.sector, mask)
    with pytest.raises(ValueError, match="采样编号"):
        weather_frame(scene, dict(row, sample_id="VTEST-00000100"))


def test_dni_acceptance_restarts_changed_forecast_without_mixing_issues(monkeypatch):
    from datetime import datetime, timedelta
    from urllib.error import HTTPError
    from urllib.parse import parse_qs, urlsplit
    from scripts import check_hami_v5_dni as audit

    offsets = [0, 30, 60, 120, 180]
    when = datetime.fromisoformat("2026-06-21T13:42:00+08:00")
    def source(issue):
        return dict(session="sim", quality="good", current=dict(state="normal"),
                    assessment=dict(forecastId=issue, branches=["hold"], previewOffsets=offsets,
                                    issueSimAt=when.isoformat()))
    def get(path):
        if path.startswith("current"):
            return source(next_id)
        args = parse_qs(urlsplit(path).query)
        key, offset = args["id"][0], int(args["offset"][0])
        if offset == 30 and key == "old":
            raise HTTPError(path, 409, "expired", {}, None)
        times = [dict(offset=n, simAt=(when+timedelta(seconds=n)).isoformat()) for n in offsets]
        return dict(forecastId=key, branch="hold", groundStrip=times, **times[offsets.index(offset)])
    monkeypatch.setattr(audit, "verify", lambda row, *_: dict(issue=row["forecastId"], offset=row["offset"]))
    next_id = "new"
    result = audit.verify_forecast(get, source("old"), {})
    assert [item["issue"] for item in result["forecast"]] == ["new"] * len(offsets)
    assert [item["offset"] for item in result["forecast"]] == offsets
    next_id = "old"
    with pytest.raises(HTTPError):
        audit.verify_forecast(get, source("old"), {})
