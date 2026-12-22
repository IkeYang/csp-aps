"""Open fixture covers the same writer, optics, clock, seals and replay reader as the site."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from cspaps.hami import PANEL_NAMES
from cspaps.hami_v3.common import means
from cspaps.hami_v4.exchange import decoded, load_scene
from cspaps.hami_v4.spec import normalize
from cspaps.hami_v5 import catalog, film_dni
from cspaps.hami_v5.model import SAMPLE, DayModel, attach_day
from cspaps.hami_v5.synthetic import SIZE, check


@pytest.mark.parametrize("code", ["B", "EARLY"])
def test_sealed_renewable_input_and_action_clock(code):
    a = catalog.scene(code)
    d = catalog.info(code)
    geom = d["geometry"]
    if SAMPLE:
        assert geom["dataset"] == "synthetic" and a.data["id"] == "DEMO-" + code
        assert len(a.xyz) == SIZE and all(k.startswith("DEMO-") for k in a.data["kks"])
        assert np.bincount(a.sector).min() >= 6 and len(set(a.data["ids"])) == SIZE
        assert a.data["cfg"]["optics"] == "joint-rect/1"
        assert check(Path(catalog.SAMPLE))["mirrors"] == len(a.xyz)
    else:
        assert geom["dataset"] == "candidate"
    assert set(("aps", "hold", "conservative")) <= a.data["branches"].keys()
    assert d["operation"]["early"] == (6 if code == "EARLY" else 0)
    if code == "EARLY":
        assert a.data["branches"]["fixed"]["commands"]
    cmd = a.data["branches"]["aps"]["commands"][0]
    before, after = [catalog.frame(code, "aps", cmd["effective"], side) for side in ("before", "after")]
    assert before["online"] - after["online"] == cmd["removed"] - cmd["added"]
    assert before["fd"] != after["fd"]
    for k in ("mean", "minimum", "maximum", "raster", "shaded", "sectorMean", "sectorCount"):
        assert before["ground"].get(k) == after["ground"].get(k)
    assert after["ground"]["count"] == sum(after["ground"]["sectorCount"]) == len(a.xyz)
    assert len(catalog.timeline(code, "aps")["rows"]) >= 300
    for branch in ("hold", "aps", "conservative"):
        t = 106 if code == "EARLY" else 112
        raw = catalog.frame(code, branch, t)
        frame = a.frame(branch, t)
        row = frame["record"]
        assert set(raw["panelState"]) == set(PANEL_NAMES)
        temp = means(row["temp"])
        _, sc = normalize(a.data["cfg"])
        for k, name in enumerate(PANEL_NAMES):
            h = raw["panelState"][name]
            assert h["temperature"] == pytest.approx(temp[k])
            assert np.isfinite(h["flow"]) and h["flow"] > 0
            q = sc.query(name, 0.5, temp=h["temperature"], flow=h["flow"])
            assert q["valid"] and q["check"] == pytest.approx(q["limit"] * sc.check)
        assert np.isfinite(frame["fd"]).all() and np.all(frame["fd"] >= 0)
        assert raw["ground"]["mean"] == pytest.approx(frame["dni"].mean())
        assert decoded(raw["on"], "u1").sum() == raw["online"]
        clock = dict(
            run_id=raw["run"],
            sha=a.signature,
            branch=branch,
            sim_s=t,
            phase=row["phase"],
            action=row["action"],
            online=raw["online"],
        )
        assert film_dni.weather_frame(a, clock) == raw["ground"]
        with pytest.raises(ValueError):
            film_dni.weather_frame(a, dict(clock, phase=clock["phase"] + 0.5))
    if SAMPLE:
        # The compact field has its own hypothetical low capacity. Never
        # transfer archive readings or infer an engineering approval.
        assert not a.data["branches"]["hold"]["summary"]["passed"]
        assert all(a.data["branches"][b]["summary"]["passed"] for b in ("aps", "conservative"))
        assert a.data["scenario"]["source"] == "custom"
        assert not a.data["scenario"]["approved"]


def test_bad_zip_scene_and_missing_archive_do_not_fall_back(tmp_path):
    m = DayModel()
    assert m.s.n == len(m.s.kks) and m.window(m.start)
    if SAMPLE:
        assert m.s.n == SIZE and all(k.startswith("DEMO-") for k in m.s.kks)
    src = m.root / "days" / m.day
    dest = tmp_path / "days" / m.day
    dest.mkdir(parents=True)
    for name in ("schedule.zip", "schedule.sha.json"):
        shutil.copyfile(src / name, dest / name)
    (dest / "schedule.zip").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="摘要"):
        attach_day(m.day, tmp_path)
    (dest / "schedule.zip").unlink()
    with pytest.raises(FileNotFoundError):
        attach_day(m.day, tmp_path)
    shutil.copyfile(src / "schedule.zip", dest / "schedule.zip")
    assert attach_day(m.day, tmp_path)[0].signature == m.s.signature
    scene = catalog.scene("B")
    folder = catalog.V4_OUT / "runs" / scene.data["id"]
    with pytest.raises(ValueError, match="校验"):
        load_scene(folder, scene.data["id"], "stale")
    shutil.copyfile(folder / "manifest.json", tmp_path / "manifest.json")
    (tmp_path / "scene.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="校验"):
        load_scene(tmp_path, scene.data["id"])
    assert load_scene(folder, scene.data["id"], scene.signature).signature == scene.signature
    json.dumps(catalog.timeline("B", "aps"), allow_nan=False)
