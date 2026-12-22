"""Web replay integrity: event order, energy, masks and result provenance."""
import base64
import shutil

import numpy as np
import pytest

from cspaps.hami_dashboard import DEFAULT, LAYOUT, PANELS, build_html, load_hami_data, validate_request

local = pytest.mark.skipif(not (DEFAULT / "replay.npz").is_file() or not LAYOUT.is_file(),
                           reason="run the Hami case locally first")


@pytest.mark.parametrize("field,value", [("dni", 0), ("dni", "nan"), ("panel", "E9"),
                                         ("time", "2026-12-31T23:24"), ("panel", "W01")])
def test_invalid_inputs_are_rejected(field, value):
    data = {"time": "2026-06-21T13:42", "dni": 800, "panel": "E2"}
    data[field] = value
    with pytest.raises(ValueError):
        validate_request(data)


@local
def test_hami_replay_preserves_time_energy_aims_and_integer_activations():
    data = load_hami_data()
    meta = data["meta"]
    assert len(PANELS) == len(data["aims"]) == 16
    assert len(data["field"]) == sum(r[4] for r in data["aims"]) == meta["mirrors"]
    assert len(data["static"]) == 2
    for name in ("moving", "sudden"):
        rows = data[name]
        assert len(rows) == 1 + meta["duration_s"] // meta["dt_s"]
        first = rows[0]
        np.testing.assert_allclose(data["aims"][first["panel"]][:2],
                                   [first["azimuth_deg"], first["z_m"]], atol=1e-6)
        prev = {}
        for r in rows:
            for kind in ("static", "dynamic"):
                state = r[kind]
                assert state["feasible"]
                assert state["interval_peak"] <= 565.000001
                assert state["interval_peak"] <= state["worst_peak"] <= 565.000001
                assert state["worst_mass"] in meta["inventory_cases_kg"]
                assert 0. <= state["peak_offset"] <= meta["dt_s"] + 1e-9
                assert state["ratio"] <= 1 - meta["margin"] + 1e-9
                mask = np.unpackbits(np.frombuffer(base64.b64decode(state["on"]), dtype=np.uint8))
                assert mask.sum() + state["off"] == len(data["field"])
                old = prev.get(kind, mask)
                assert state["removed"] == np.count_nonzero(old > mask)
                assert state["restored"] == np.count_nonzero(old < mask)
                prev[kind] = mask
                assert sum(v[0] for v in state["circuit"]) == pytest.approx(state["power"], abs=.009)
                for route in meta["paths"].values():
                    upstream = 290.
                    for panel in route:
                        _, inlet, outlet, _ = state["circuit"][PANELS.index(panel)]
                        assert upstream == inlet
                        upstream = outlet
                    assert upstream <= 565.
    assert [r["sec"] for r in data["sudden"] if r["cloud"]] == list(range(75, 300, 15))


@local
def test_hami_mismatched_static_input_is_not_displayed(tmp_path):
    for path in DEFAULT.iterdir():
        if path.suffix in {".csv", ".npz", ".json"}:
            shutil.copy(path, tmp_path)
    with (tmp_path / "static.csv").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="不匹配"):
        load_hami_data(tmp_path)


@local
def test_offline_export_embeds_every_scene_without_remote_dependencies():
    html = build_html()
    assert '"server":false' in html
    assert "/*DATA*/" not in html and "/*SCENE*/" not in html and "/*APS*/" not in html
    assert "<script src=" not in html
    assert all(term not in html for term in ("年度", "全年", "布局优化"))
    assert 'data-mode="static"' in html and 'data-mode="dynamic"' in html


@pytest.mark.parametrize("command,phase", [("aps", "static"), ("realtime", "all")])
def test_station_cli_uses_the_sector_thermal_solver(monkeypatch, tmp_path, command, phase):
    from cspaps import cli, hami_dashboard, hami_study

    calls = []
    monkeypatch.setattr(hami_dashboard, "ensure_layout", lambda: None)
    monkeypatch.setattr(hami_dashboard, "export", lambda *a, **kw: None)
    monkeypatch.setattr(hami_study, "solve", lambda *a, **kw: calls.append(kw))
    case = LAYOUT.with_name("case.yaml")
    args = [command, str(case), "--time", "2026-10-07 14:31", "--dni", "758", "--out", str(tmp_path)]
    if command == "realtime":
        args += ["--panel", "W6"]
    assert cli.main(args) == 0
    assert calls == [dict(time="2026-10-07 14:31", dni=758., panel="E2" if phase == "static" else "W6",
                          phase=phase)]


def test_aps_gui_selects_hami_outside_repo_before_bootstrap(monkeypatch, tmp_path):
    from cspaps import cli, hami_dashboard

    station = tmp_path / "cases" / "hami_phase1"
    station.mkdir(parents=True)
    (station / "case.yaml").touch()
    monkeypatch.setattr(hami_dashboard, "LAYOUT", station / "layout.csv")
    monkeypatch.chdir(tmp_path.parent)
    urls = []
    monkeypatch.setattr(hami_dashboard, "open_project", lambda port: urls.append(port))
    assert cli.main(["gui", "--port", "8976"]) == 0
    assert urls == [8976]


def test_dashboard_rejects_batch_requests():
    with pytest.raises(ValueError):
        validate_request(dict(time="2026-06-21T13:42", dni=800, panel="E2", year=2026))
