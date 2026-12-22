"""Off-line APS comparisons preserve one frozen objective and the physical joint replay."""

import itertools
import json
from types import SimpleNamespace

import numpy as np
import pytest

from cspaps.hami_v3.common import sha
from cspaps.hami_v4.spec import digest, write
from cspaps.hami_v5 import dense, research, study


def fixture():
    return SimpleNamespace(
        n=16,
        mask=[np.ones(16, bool)],
        available=np.ones(16, bool),
        sector=np.arange(16),
        pose=np.column_stack((11.25 + 22.5 * np.arange(16), np.full(16, 200.0))),
    )


def response():
    maps = np.array([[[2.0, 6.0], [3.0, 1.0]], [[3.0, 1.0], [1.0, 3.0]], [[6.0, 2.0], [1.0, 4.0]]])
    return study.Library(
        np.arange(3),
        np.array([196.0, 204.0]),
        11.25,
        maps,
        maps / 2.0,
        maps.sum(axis=2) / 2.0,
        np.ones((3, 2), bool),
        np.array([0.5, 1.0, 0.75]),
    )


def test_heights_do_not_move_apertures_or_change_background():
    z = study.target_heights(200.0, 196.515)
    assert z.tolist() == [194.0, 196.515, 198.0, 200.0, 202.0, 204.0, 206.0]
    assert study.candidate_sets(z, 200.0, 196.515) == ((1,), (1, 6), tuple(range(7)))
    with pytest.raises(ValueError, match="重复"):
        study.target_heights(200.0, 200.0)
    with pytest.raises(ValueError):
        study.background(fixture(), "E1", "unknown")
    s = fixture()
    for p, expected in (("E1", [1, 15]), ("W1", [0, 14])):
        assert not study.background(s, p, "off").any()
        assert np.flatnonzero(study.background(s, p, "neighbors")).tolist() == expected
        assert study.background(s, p, "field").sum() == 15
    s.available[1] = False
    assert study.background(s, "E1", "field").sum() == 14
    assert not study.background(s, "E1", "neighbors")[1]


@pytest.mark.parametrize("weight", [[0.0, 1.0, 1.0], [0.5, 0.8, 0.66], [1.0, 1.0, 1.0]])
def test_frozen_bound_against_enumeration_with_branch_limits(weight):
    lib = response()
    w = np.array(weight)
    caps = np.array([6.0, 5.0])
    train = np.array([2.1, 2.4])
    answer = study.decision(lib, (0, 1), caps, train, coefficient=w)

    def apply(x):
        used = [(i, k) for i, k in enumerate(x) if k >= 0]
        load = sum((w[i] * lib.maps[i, k] for i, k in used), np.zeros(2))
        if np.any(load > caps + 1.0e-10) or np.any(load / 2 > train + 1.0e-10):
            return -np.inf
        return float(load.sum() / 2)

    truth = max(map(apply, itertools.product((-1, 0, 1), repeat=3)))
    assert answer.power == pytest.approx(apply(answer.choice))
    assert answer.power <= truth + 1.0e-9 <= answer.bound + 2.0e-9
    assert truth <= (lib.power.max(axis=1) * w).sum()
    if weight[0] == 0:
        assert answer.choice[0] == -1
    assert study.decision(lib, (0,), np.array([-1.0, 0.0])) is None
    assert study.decision(lib, (1,), caps, -train) is None
    assert "timeout" in study.decision(lib, (0, 1), caps, train, seconds=0).status
    with pytest.raises(ValueError, match="可见"):
        study.decision(lib, (0,), caps, coefficient=np.array([0.5, 1.0, np.nan]))


def test_infeasible_background_unavailable_and_invisible_mirror_rejected():
    lib = response()
    s = fixture()
    mask = s.available.copy()
    mask[lib.ix] = False
    pose, on = study.materialize(s, lib, mask, np.array([1, -1, 0]))
    assert np.array_equal(on[:3], [True, False, True])
    assert np.array_equal(pose[:3, 1], [204.0, 200.0, 196.0])
    assert not mask[:3].any()
    assert np.all(s.pose[:, 1] == 200.0)
    for choice in ([1, -2, 0], [0, 0, 3], [0, 0], [1.0, 0.0, 0.0]):
        with pytest.raises(ValueError):
            study.materialize(s, lib, mask, np.array(choice))
    for wrong in [s.available, mask]:
        if wrong is mask:
            lib.visible[0, 1] = False
        with pytest.raises(ValueError):
            study.materialize(s, lib, wrong, np.ones(3, int))
    s.available[-1] = False
    with pytest.raises(ValueError, match="不可用"):
        study.materialize(s, lib, mask, np.zeros(3, int))


def test_quota_never_borrows_more_than_remaining_capacity():
    demand = np.array([[1.0, 0.0, 2.0, 0.1], [3.0, 0.0, 5.0, 0.2], [6.0, 0.0, 1.0, 0.6]])
    caps = np.array([5.0, 8.0, 0.0, 1.0])
    allocation = study.quotas(demand, caps)
    np.testing.assert_allclose(allocation.sum(axis=0), [5.0, 0.0, 0.0, 0.9])
    assert np.all(allocation <= demand)
    np.testing.assert_allclose(allocation[:, 0], [0.5, 1.5, 3.0])
    for invalid in [-0.01, np.nan, np.inf]:
        with pytest.raises(ValueError):
            study.quotas(demand, np.array([1.0, 2.0, invalid, 0.0]))


def test_bundle_refuses_wrong_site_and_changed_evidence(tmp_path, monkeypatch):
    monkeypatch.delenv("HAMI_V5_SYNTHETIC", raising=False)
    root = tmp_path / "experiment"
    inputs = dict(dataset="candidate", layoutSha256="a", mirrors=3)
    exp = digest(inputs)
    write(root / "input.json", dict(inputs, experiment=exp))
    write(root / "comparison.json", dict(schema=study.PROTOCOL, experiment=exp, inputs=inputs))
    for name in ("comparison.csv", "cross-screen.csv", "quotas.npz"):
        (root / name).write_bytes(b"ok")
    write(root / "manifest.json", dict(experiment=exp, files={p.name: sha(p) for p in root.iterdir()}))
    model = SimpleNamespace(s=SimpleNamespace(n=3, meta={"layout_sha256": "a"}))
    assert research.validated(root, model)["experiment"] == exp
    model.s.meta["layout_sha256"] = "b"
    with pytest.raises(ValueError, match="镜表"):
        research.validated(root, model)
    with monkeypatch.context() as m:
        m.setenv("HAMI_V5_SYNTHETIC", "fixture")
        with pytest.raises(ValueError, match="合成"):
            research.validated(root)
    (root / "comparison.csv").write_bytes(b"other")
    with pytest.raises(ValueError, match="归档"):
        research.validated(root)


def test_coarse_id_cannot_impersonate_dense_minimum(tmp_path, monkeypatch):
    import pandas as pd

    monkeypatch.setattr(dense, "OUT", tmp_path)
    root = tmp_path / "validation/receiver"
    root.mkdir(parents=True)
    path = root / "B112.csv.gz"
    names = tuple(study.PANEL_NAMES)
    f = pd.DataFrame(dict(cell=np.arange(16), panel=names, az_deg=(np.arange(16) + 0.5) * 22.5, height_m=200.0))
    for b in ["hold", "aps"]:
        q = np.arange(16) + (940 if b == "hold" else 800)
        for name, values in zip(
            ("FD", "AFD", "check", "left", "physical"), (q, 1000.0, 950.0, 950.0 - q, 1000.0 - q)
        ):
            f[b + "_" + name] = values
    f.to_csv(path, index=False)
    meta = dict(id="demo", scene="v1", time_s=112, unit="kW/m²", files={path.name: sha(path)}, grid="16×1")
    (root / "source.json").write_text(json.dumps(meta))
    model = SimpleNamespace(
        signature="v1", data=dict(id="demo", panels=names, receiver=dict(bottom=192.0, height=16.0), check=0.95)
    )
    r = dict(valid=True, t=112, tight=dict(cell=15, grid="16×1"), left=-5.0)
    assert dense.archived_dense(model, "hold", r)["over"] == 5
    assert not dense.archived_dense(model, "hold", dict(r, tight=dict(cell=15, grid="16×2")))["valid"]
    assert dense.archived_dense(model, "hold", dict(r, t=113)) is None
    assert dense.archived_dense(model, "aps", dict(r, left=135.0))["over"] == 0
    path.write_bytes(b"not the signed grid")
    assert not dense.archived_dense(model, "hold", r)["valid"]
    path.unlink()
    assert dense.archived_dense(model, "hold", r) is None


def test_fresh_study_directory_preflight(tmp_path):
    from cspaps.hami_v4.resources import ensure_capacity

    child = tmp_path / "new" / "work"
    ensure_capacity(child, 0.01)
    assert not child.exists()
