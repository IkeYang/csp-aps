import json
from datetime import datetime, timezone
from hashlib import sha256

import numpy as np
import pytest

from cspaps.hami_v3.afd import ALL, preset, resolve
from cspaps.hami_v4.exchange import decoded
from cspaps.hami_v5.evidence import report
from cspaps.hami_v5.limits import DEFAULT_FIELDS, grid_review, preflight

WHEN = datetime(2026, 6, 1, tzinfo=timezone.utc)


def table():
    text = "panel,u,value,type,unit\n" + "".join(f"{k},{u},900,absolute,kW/m2\n" for k in ALL for u in (0, 1))
    return dict(
        csv=text,
        manifest=dict(
            DEFAULT_FIELDS,
            source="vendor",
            version="demo",
            signedBy="test",
            sha256=sha256(text.encode()).hexdigest(),
            basis="absorbed",
            alpha=0.9,
            validFrom="2026-01-01T00:00:00Z",
            validUntil="2026-12-01T00:00:00Z",
            temperatureC=[290, 565],
            flowKgS=[100, 426.8],
        ),
        temperatureC=300.0,
        flowKgS=420.0,
    )


def test_authority_never_comes_from_user():
    res = preflight(table(), now=WHEN)
    assert res["compatible"] and not res["approved"] and not res["usableForControl"]
    assert set(res["covered"]) == set(ALL)
    assert res["values"][0]["maximum"] == 1000
    for bad in (
        dict(source="approved"),
        dict(direction="up"),
        dict(history="rolling"),
        dict(tube=3),
        dict(lateral="required"),
        dict(approved=True),
        dict(version=""),
        dict(signedBy=""),
        dict(area="tube_wall"),
        dict(alpha=None),
        dict(flowKgS=[0, 426.8]),
        dict(sha256=""),
        dict(validUntil="2026-04-01T00:00:00Z"),
        dict(temperature="wall"),
        dict(unit="W/m2"),
    ):
        obj = table()
        obj["manifest"].update(bad)
        with pytest.raises(ValueError):
            preflight(obj, now=WHEN)
    for bad in (dict(flowKgS=None), dict(flowKgS=0.0), dict(temperatureC=np.nan)):
        with pytest.raises(ValueError):
            preflight(dict(table(), **bad), now=WHEN)
    obj = table()
    obj["csv"] = "\n".join(obj["csv"].splitlines()[:-2])
    obj["manifest"]["sha256"] = sha256(obj["csv"].encode()).hexdigest()
    with pytest.raises(ValueError, match="缺少"):
        preflight(obj, now=WHEN)


def test_wire_precision_touch_and_over_are_distinct():
    sc = resolve("S3-P0")
    sample = [938.0, 950.0, 950.0 + 1.0e-10, 951.0, 1000.0, 1001.0, 0.0]
    rev = grid_review(sample, [1000.0] * 6 + [0], sc, (1, 7), True)
    assert decoded(rev["fd64"])[2] > 950.0
    assert decoded(rev["flags"], "u1").tolist() == [4, 40, 96, 96, 112, 224, 30]
    assert rev["counts"]["afd_over"] == 1 and rev["counts"]["check_over"] == 4
    assert rev["minimumRaw"] == -1 and rev["minimumCheck"] == -51.0
    assert rev["maxCheckRatio"] == pytest.approx(1001 / 950)
    changed = resolve(preset(margin=0.12, solver_reserve=0.02))
    assert grid_review([880], [1000], changed, (1, 1), True)["minimumCheck"] == 0
    invalid = grid_review([0], [np.nan], sc, (1, 1), False)
    assert invalid["flags"] is None and invalid["extrema"] is None
    json.dumps(invalid, allow_nan=False)


def test_evidence_does_not_assume_a_loaded_plan():
    d = report(None)
    assert not d["approved"] and d["layout"]["status"] == "missing" and d["runtime"] is None
    assert len(d["loads"]) == 8 and d["loads"][5]["flowKgS"] == 719.4
    assert d["loads"][5]["status"] == "conflict"
    assert {r["status"] for r in d["rows"]}.isdisjoint({"calibrated", "approved"})
    assert all(
        set(("source", "version", "status", "validUntil", "unit", "basis", "conversion", "module")) <= set(r)
        for r in d["rows"]
    )
