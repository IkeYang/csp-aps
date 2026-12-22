"""AFD scenarios and preset cases must use V4 source values and safety checks."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from cspaps.hami import PANEL_NAMES
from cspaps.hami_v4.spec import normalize
from cspaps.hami_v5 import afd, catalog, daily, examples


def test_preview_all_levels_profiles_and_branches():
    cfg = afd.settings(normalize({})[0])
    book = afd.options()
    assert sorted(book["levels"].values()) == [700, 850, 1000, 1150, 1300]
    assert len(book["profiles"]) == 5 and len(book["conditions"]) == len(book["examples"]) == 6
    for level in book["levels"]:
        for p in book["profiles"]:
            custom = dict(cfg, scenario=level+"-"+p, modifier="combined", scope=["E1", "W6", "E7"])
            _, scenario = normalize(custom)
            for panel in ("E1", "W6", "E7", "W2"):
                result = afd.preview(dict(cfg=custom, panel=panel, u=.72, state=dict(temperature=455., flow=315.)))
                idx = PANEL_NAMES.index(panel)
                shape = scenario.shape(np.array([idx]), np.array([.72]))[0]
                factor, _ = scenario.correction_array(np.full(16,455.), np.full(2,315.))
                point = result["sample"]
                assert point["limit"] == pytest.approx(shape * factor[idx])
                assert point["check"] == pytest.approx(point["limit"]*.95)
                assert point["work"] == pytest.approx(point["limit"]*.938)


@pytest.mark.hami_archive
def test_simulated_limits_follow_both_serial_routes_and_sector_selection():
    info = catalog.info("B")
    f = catalog.frame("B", "aps", 112)
    row = f["archived"]["c"]
    states = f["panelState"]
    assert set(states) == set(PANEL_NAMES)
    for i, path in enumerate(info["geometry"]["paths"].values()):
        inlet = 290.
        for j, name in enumerate(path):
            out = row["temp"][i][j]
            assert states[name] == pytest.approx({"temperature":(inlet+out)*.5, "flow":row["flow"][i]})
            inlet = out
    q = afd.preview(dict(cfg=info["afd"], panel="E1", u=.5, state=states["E1"]))["sample"]
    assert q["limit"] == pytest.approx(986.65320774577)
    assert q["check"] == pytest.approx(937.32054735848)
    assert q["work"] == pytest.approx(925.48070886553)
    assert not afd.panel_states({"valid":False}, info["geometry"]["paths"])


def test_single_day_and_case_keep_the_same_afds_and_verify_source():
    base = catalog.scene("B")
    chosen = dict(afd.settings(base.data["cfg"]), scope=["E1","W6"], scenario="S2-P3",
                  background="S3-P0", modifier="combined", beta=.12, a=.08, b=.09)
    request = dict(case="B", sha=base.signature, cfg=chosen, weather="short", pump="constant",
                   dni=820.,flow=[400.,410.])
    test = afd.trial_settings(request, base)
    assert test["dispatch"] == "E1" and test["mode"] == "dual"
    model = NS(s=NS(kks=[]),cfg=base.data["cfg"])
    day, _ = daily.configuration(dict(chosen, date="2026-07-18", dni=820., flow=request["flow"], buffer=2.,
                                      unavailable=[],mode="dual"), model)
    assert afd.settings(day) == afd.settings(test) == chosen
    assert base.data["cfg"]["scenario"] == "S3-P0"
    with pytest.raises(ValueError):
        afd.trial_settings(dict(request,sha="mismatch"),base)
    with pytest.raises(ValueError):
        afd.checked(dict(chosen, scope=["Z1"]))
    with pytest.raises(ValueError):
        afd.preview(dict(cfg=chosen,panel="E1",u=.5,state=dict(temperature=450,flow=-1.)))


@pytest.mark.hami_archive
def test_prebuilt_examples_are_paired_and_comparisons_are_gated():
    groups = examples.catalog()
    assert len(groups["weather"]) == len(groups["limits"]) == 6
    assert set(x["id"] for x in groups["weather"]) & set(x["id"] for x in groups["limits"]) == {"SIM-BREAK"}
    assert all(examples.manifest(k)["cfg"]["weather"] == "break" for k in examples.LIMITS)
    assert len({examples.manifest(k)["scenario_id"] for k in examples.WEATHER}) == 1
    assert examples.item("SIM-SHORT")["actions"] == examples.item("SIM-CLEAR")["actions"] == 0
    assert examples.item("SIM-BREAK")["gain"] == pytest.approx(.523697598)
    assert examples.item("SIM-LOWER")["aimed"] > 0
    assert examples.item("SIM-WIDE")["conservative"] is False
    assert examples.item("SIM-WIDE")["gain"] is None


def test_exited_trial_is_finalized_even_when_next_submit_precedes_listing(tmp_path, monkeypatch):
    jobs = daily.DailyJobs(tmp_path, scoped=False)
    prior = jobs.trials / "AFD-20261221-120000-123ABC"
    prior.mkdir()
    daily.status(prior, id=prior.name, state="running")
    jobs.running = (prior, NS(poll=lambda: 1))
    monkeypatch.setattr(daily.subprocess, "Popen", lambda *a, **kw: NS(poll=lambda: None))
    queued = jobs._submit(dict(cfg={"time": "2026-06-21", "scenario": "S3-P0"}))
    assert queued["state"] == "queued"
    assert jobs.listing(trials=True)[0]["state"] == "failed"
    with pytest.raises(ValueError, match="后台 APS 计算"):
        jobs._submit(dict(cfg={}))
