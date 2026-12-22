"""No Hami mirror table is required for these optical counterexamples."""

from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest

from cspaps import load_case
from cspaps.hami import beams_at, salt_temperatures
from cspaps.hami_v3.afd import audit, metrics, preset, resolve
from cspaps.hami_v3.common import GRIDS, heat, incident
from cspaps.hami_v3.static import verify
from cspaps.hami_v3.witness import contributions, points
from cspaps.receiver import build_grid, surface_normal, surface_point


def apparatus(shift=0.0, az=11.25):
    case = load_case("cases/hami_phase1/case.yaml")
    rec = case.receiver
    grids = []
    for n, h in GRIDS:
        g = build_grid(rec, n, h)
        if shift:
            a = g.azimuth_deg + shift * 360 / n
            z = g.z + shift * rec.height / h
            g = replace(
                g,
                azimuth_deg=a,
                z=z,
                points=surface_point(rec, np.tile(a, h), np.repeat(z, n)),
                normals=surface_normal(np.tile(a, h)),
            )
        grids.append(g)
    s = NS(available=np.ones(1, dtype=bool), model=NS(rec=rec), grids=tuple(grids))
    b = beams_at(
        case,
        np.array([[100.0, 500.0, 4.62]]),
        np.array([az]),
        np.array([200.0]),
        np.array([0.0, -0.6, 0.8]),
        800.0,
    )
    return s, b


def curve(value=0.0, width=0.001, field="forbidden", panel="E1"):
    knots = [
        (0, 1000),
        (0.5 - 2 * width, 1000),
        (0.5 - width, value),
        (0.5 + width, value),
        (0.5 + 2 * width, 1000),
        (1, 1000),
    ]
    text = f"panel,u,value,type,unit,{field}\n" + "".join(
        f"{panel},{u},{x},absolute,kW/m2,{str(x == 0).lower()}\n" for u, x in knots
    )
    return resolve(preset("S3-P0", scope=panel, source="csv", csv=text))


@pytest.mark.parametrize("shift,az,panel", [(0.0, 11.25, "E1"), (0.23, 0.0, "W1"), (-0.15, 359.999, "E1")])
@pytest.mark.parametrize("value,field", [(0.0, "forbidden"), (0.001, "forbidden"), (0.0, "zero_capacity")])
def test_invisible_band(shift, az, panel, value, field):
    s, b = apparatus(shift, az)
    sc = curve(value, 0.00005 if value else 0.001, field, panel)
    mask = s.available
    flow = np.array([426.8] * 2)
    t = salt_temperatures(heat(incident(b, s.grids[0]), s.grids[0]), flow)
    checks, fields = verify(s, sc, b, mask, t, flow)
    for g, r, (q, L) in zip(s.grids, checks, fields):
        assert r["grid_only_pass"] and not r["check_pass"]
        assert L.min() > value and r["raw_min_kw"] == value
        assert r["witness"]["detail"]["panel"] == panel
        assert r["witness"]["detail"]["upperFD1mm"] >= r["witness"]["detail"]["fd"]
        assert (r["forbidden"] > 0) == (value == 0 and field == "forbidden")
        assert (r["zero_incident"] > 0) == (field == "zero_capacity")
        assert r["power_mw"] == heat(q, g).sum()
        assert r["witness"]["detail"]["contributors"][0]["id"] == 0
    dark, _ = verify(s, sc, b, ~mask, t, flow)
    assert all(r["check_pass"] and not r["forbidden"] and r["power_mw"] == 0 for r in dark)
    control, _ = verify(s, resolve("S3-P0"), b, mask, t, flow)
    assert all(r["check_pass"] for r in control)


def test_direct_flux_and_seam():
    s, b = apparatus()
    p = points(s.model.rec, curve(), aims=b.aim)
    q = p.project(b)
    assert np.any(p.azimuth_deg == 0.0) and np.any(p.azimuth_deg > 359.99999)
    i = np.argmin(np.linalg.norm(p.points - b.aim, axis=1))
    assert q[i] == pytest.approx(0.96645721412, rel=1.0e-6)
    assert q[i] == pytest.approx(contributions(b, p, i).sum(), rel=1.0e-13)
    assert not hasattr(p, "cell_area")


def test_units_thresholds_and_unsupported_inputs():
    sc = resolve("S3-P0")
    a = metrics([938, 950, 951, 1000, 1001], [1000] * 5, sc)
    assert np.flatnonzero(a["check_touch"]).tolist() == [1]
    assert np.flatnonzero(a["work_touch"]).tolist() == [0]
    assert np.flatnonzero(a["afd_touch"]).tolist() == [3]
    assert a["raw_left"].tolist() == [62, 50, 49, 0, -1]
    assert a["left"].tolist() == [12, 0, -1, -50, -51]
    assert a["check_ratio"][1] == 1 and a["afd_ratio"][1] == 0.95
    assert not audit([1.0e-30], [0], sc)["check_pass"]
    assert audit([0], [0], sc)["check_ratio"] is None
    for key in ("tube", "lateral", "direction", "history"):
        assert not sc.query("E1", 0.5, **{key: 1})["valid"]
    assert curve().query("E1", 0.5)["forbidden"]
    assert curve(field="zero_capacity").query("E1", 0.5)["zero_capacity"]
