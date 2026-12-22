import numpy as np
import pytest

from cspaps.hami import PANEL_NAMES, PATH_INDEX, SERIES_PATHS, salt_temperatures
from cspaps.hami_v4.spec import read, write
from cspaps.hami_v5.catalog import scene
from cspaps.hami_v5.thermal import audit, export, forward, path_indices, readback


def test_path_balance_dark_steady_and_pulse():
    t = np.array([0.0, 0.7, 2.0, 2.0, 4.0, 6.0, 9.0, 30.0, 70.0, 120.0])
    flows = np.tile([330.0, 220.0], (len(t), 1))
    dark = np.zeros((len(t), 16))
    initial = np.full((2, 8), 290.0)
    assert np.array_equal(path_indices(PANEL_NAMES, SERIES_PATHS), PATH_INDEX)
    with pytest.raises(ValueError, match="换侧"):
        audit(t, dark, flows, initial, 2000.0, paths={"A": SERIES_PATHS["B"], "B": SERIES_PATHS["A"]})
    assert np.all(audit(t, dark, flows, initial, 2000.0, total=flows.sum(axis=1))["temp"] == 290.0)
    with pytest.raises(ValueError, match="守恒"):
        audit(t, dark, flows, initial, 2000.0, total=flows.sum(axis=1) + 0.01)
    with pytest.raises(ValueError, match="流量"):
        audit(t, dark, flows * 0, initial, 2000.0)
    q = np.full_like(dark, 10.0)
    steady = salt_temperatures(q[0], flows[0])
    check = audit(t, q, flows, steady, 2000.0)
    np.testing.assert_allclose(check["temp"], np.broadcast_to(steady, check["temp"].shape), atol=1e-10, rtol=0)
    for mass in (500.0, 2000.0, 6000.0):
        pulse = dark.copy()
        pulse[:3, 0] = 10.0
        r = audit(t, pulse, flows, initial, mass)
        assert np.all(r["temp"][:, 1, :] == 290.0)
        assert r["temp"][2, 0, 0] > r["temp"][2, 0, 1] > r["temp"][2, 0, 2]
        assert r["temp"][:, 0, 0].argmax() < r["temp"][:, 0, 7].argmax()
        np.testing.assert_array_equal(r["temp"][2], r["temp"][3])
        assert r["maxStepResidualMJ"] < 1e-8 and abs(r["netInputMJ"][0] - 20) < 1e-10
        assert abs(r["residualMJ"][0]) < 1e-8
        swap = dark.copy()
        swap[:3, 15] = 10.0
        other = audit(t, swap, flows[:, ::-1], initial, mass)
        np.testing.assert_allclose(r["temp"][:, ::-1], other["temp"], rtol=0, atol=1e-12)
        cool = audit(t, pulse, flows, initial, mass, losses=pulse * 0.10)
        assert cool["netInputMJ"][0] == pytest.approx(18.0)
        assert audit(t, q, flows * 0.1, initial, mass)["endC"][1] > audit(t, q, flows, initial, mass)["endC"][1]


def test_surface_forward_and_readback_identify_archive(tmp_path):
    root = export(scene("B"), "aps", tmp_path / "thermal")
    answer = forward(root)
    assert answer["matched"] and not answer["validatedPlant"]
    assert max(map(abs, answer["thermal"]["residualMJ"])) < 1e-7
    out = root / "independent.json"
    write(out, answer)
    assert not readback(root, out)["verifiedPlant"]
    for invalid in (dict(inputId="stale"), dict(units={}), dict(schema="old"), dict(mechanical={})):
        write(out, dict(answer, **invalid))
        with pytest.raises(ValueError, match="回读"):
            readback(root, out)
    write(root / "input.json", dict(read(root / "input.json"), inventoryPerPanel=3000))
    with pytest.raises(ValueError, match="摘要"):
        forward(root)
