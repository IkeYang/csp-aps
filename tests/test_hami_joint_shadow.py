"""Equivalent apertures, including inactive blockers and penumbra."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from cspaps import load_case
from cspaps.hami import beams_at
from cspaps.hami_shadow import Review
from cspaps.hami_v4.plans import beams
from cspaps.hami_v5.model import Control, DayModel
from cspaps.optics import heliostat_geometry
from cspaps.receiver import build_grid
from cspaps.shading import (
    PairCache,
    ray_hits_structure,
    shading_blocking,
    shading_blocking_bruteforce,
)


def setup():
    case = load_case("cases/hami_phase1/case.yaml")
    xyz = np.array(
        [
            [x, y, 4.62 + 0.013 * (y - 200)]
            for x in (0.0, 10.0, 13.0, 20.0)
            for y in (190.0, 200.0, 210.0, 320.0, 830.0)
        ]
    )
    pose = np.tile([11.25, 200.0], (len(xyz), 1))
    on = np.arange(len(xyz)) % 6 != 1
    return case, xyz, pose, on


@pytest.mark.parametrize("angle", [3, 12, 30, 68, 89])
@pytest.mark.parametrize("samples", [4, 8, 16])
def test_two_corridors_against_every_pair(angle, samples):
    c, xyz, p, on = setup()
    a = np.radians(angle)
    solar = np.array([0.0, -np.cos(a), np.sin(a)])
    b = beams_at(c, xyz, *p.T, solar, 800.0, review=Review(samples=samples), on=on)
    n, t, _, _ = heliostat_geometry(xyz, b.aim, solar)
    n[~on] = [0, 0, 1]
    ref = shading_blocking_bruteforce(xyz, n, solar, t, c.heliostat, c.receiver, n_points=samples)
    fast = shading_blocking(xyz, n, solar, t, c.heliostat, c.receiver, PairCache(xyz), n_points=samples)
    for k in ("shading", "blocking", "combined"):
        np.testing.assert_allclose(getattr(b.visibility, k)[on], ref[k][on], atol=1.0e-15)
        np.testing.assert_allclose(fast[k][on], ref[k][on], atol=1.0e-15)
    assert np.allclose(b.visibility.shading * b.visibility.blocking, b.visibility.combined)
    if angle == 30:
        assert np.any((b.visibility.tower > 0) & (b.visibility.tower < 1))


def test_caps_tower_and_day_with_unchanged_dni():
    c, _, _, _ = setup()
    assert ray_hits_structure(np.array([0, 0, 230.0]), np.array([0, 0, -1.0]), c.receiver)
    assert not ray_hits_structure(np.array([8, 0, 200.0]), np.array([0, 0, 1.0]), c.receiver)
    for x in [0.0, 20.0]:
        day = object.__new__(DayModel)
        xyz = np.array([[x, 200.0, 4.62]])
        day.s = NS(model=NS(case=c, field=NS(xyz=xyz), rec=c.receiver), grids=(build_grid(c.receiver),))
        ctrl = Control.new(np.array([[11.25, 200.0]]), np.ones(1, bool), 0)
        w = NS(sample=lambda *_: (np.ones(1), [[], []], 0.0))
        frame = day.optical(1.0, ctrl, w, solar=(np.array([0.0, -np.sqrt(0.75), 0.5]), 800.0), exact=True)
        assert frame.dni * frame.transmission[0] == 800
        mw = frame.heat_mw.sum()
        if x == 0:
            assert mw == pytest.approx(0.0, abs=1.0e-9)
        else:
            assert mw > 0


def test_variant_and_subset_include_secondary_effects():
    c, xyz, p, on = setup()
    day = object.__new__(DayModel)
    day.s = NS(
        model=NS(case=c, field=NS(xyz=xyz), rec=c.receiver),
        grids=(build_grid(c.receiver), build_grid(c.receiver, 192, 48)),
    )
    solar = np.array([0.0, -0.8, 0.6]), 800.0
    w = NS(sample=lambda *_: (np.linspace(0.1, 1.0, len(xyz)), [[], []], 0.0))
    a = Control.new(p, on, 0)
    r = day.optical(1.0, a, w, (0, 1), solar=solar, exact=True)
    new = p.copy()
    new[on, 1] += 4.0
    m = on.copy()
    m[0:4] = ~m[0:4]
    ctrl = Control.new(new, m, 1)
    updated = day.variant(r, ctrl, (0, 1))
    independent = day.optical(1.0, ctrl, w, (0, 1), solar=solar, exact=True)
    for k in [0, 1]:
        np.testing.assert_allclose(updated.q[k], independent.q[k], atol=1.0e-12)
    np.testing.assert_allclose(updated.clear_mw, independent.clear_mw, atol=1.0e-12)
    ix = np.flatnonzero(m)[::2]
    part = beams(day.s, new, ix, vector=solar[0], dni=solar[1], review=day.review, on=m)
    np.testing.assert_allclose(part.power, independent.photons.power[ix])


def test_mask_changes_include_unchanged_neighbour_and_no_duplicate():
    from types import SimpleNamespace

    from cspaps.hami_v4.field import delta_indices

    before = SimpleNamespace(power=np.array([2.0, 1.0, 1.0, 4.0, 5.0]))
    after = SimpleNamespace(power=np.array([2.0, 3.0, 1.0, 1.0, 5.0]))
    old = np.array([True, True, True, False, True])
    new = np.array([False, True, True, True, True])
    p = np.zeros((5, 2))
    t = p.copy()
    t[4] = [12.0, 194.0]
    remove, add = delta_indices(before, after, old, new, p, t)
    assert remove.tolist() == [0, 1, 4]
    assert add.tolist() == [1, 3, 4]
    assert (
        before.power[old].sum() - before.power[remove].sum() + after.power[add].sum() == after.power[new].sum()
    )
