"""Physical identity, projection, colour, light paths and offline budget invariants."""

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from cspaps.hami_v5 import (
    assets,
    film_budget,
    film_layers,
    film_options,
    photography,
    studio,
)
from cspaps.hami_v5.film_dni import COLOR_BOOK, rgb


def test_location_binding_distinguishes_id_swaps_and_invalid_rows():
    xyz = np.array([[11.2, 39.0, 4.1], [10.0, -22.0, 8.4], [-60.0, 86.0, -5.2]])
    ids = ["03", "3", "0"]
    actual = assets.location_digest(ids, xyz)
    assert actual == assets.location_digest(ids, xyz.astype(">f8"))
    assert actual != assets.location_digest(ids, xyz[[1, 0, 2]])
    assert actual != assets.location_digest(ids[::-1], xyz)
    with pytest.raises(ValueError):
        assets.location_digest(["3", "3", "0"], xyz)
    with pytest.raises(ValueError):
        assets.location_digest(ids, xyz[:-1])
    with pytest.raises(ValueError):
        assets.location_digest(ids, xyz * np.nan)


def test_fixed_components_and_kinematic_axes_are_independent_of_gaze():
    xyz = np.array([22.0, 61.0, 4.62])
    n = np.array([[0.0, 0.0, 1.0], [0.866025403784, 0.0, 0.5], [0.12, -0.99, 0.03]])
    n = assets.normalized(n)
    geo = assets.hardware(2)
    result = assets.transform(geo, np.tile(xyz, (3, 1)), n, np.zeros(3))
    for j in [assets.FOOT, assets.POST]:
        fixed = result[:, geo[:, 3] == j]
        np.testing.assert_allclose(fixed[0], fixed[2], rtol=0.0, atol=2.0e-12)
    dish = result[:, geo[:, 3] == assets.DISH]
    for cloud in dish[1:]:
        np.testing.assert_allclose(
            np.linalg.norm(cloud - xyz, axis=1), np.linalg.norm(dish[0] - xyz, axis=1), atol=1.0e-11
        )
    for i, m in enumerate(n):
        glass = result[i, geo[:, 4] == 0]
        np.testing.assert_allclose((glass - xyz) @ m, assets.GLASS, rtol=0.0, atol=1.0e-7)
    levels = [len(assets.hardware(k)) for k in range(3)]
    assert levels[0] < levels[1] < levels[2]
    assert len(list(assets.panes())) == 11
    report = assets.manifest()
    assert report["mirror"]["outlineAreaM2"] == pytest.approx(46.9775, abs=0.001)
    assert report["mirror"]["opticalAreaM2"] == 48.5
    assert report["receiver"]["structureHeightM"] == pytest.approx(3.0 + report["receiver"]["designActiveM"])


@pytest.mark.parametrize("aspect", [16 / 9, 4 / 3, 9 / 16, 2.6])
def test_framing_uses_projection_of_asymmetric_boundary(aspect):
    xyz = np.array(
        [[-145.0, 997.0, 12.3], [710.0, 303.0, -0.28], [-413.0, -580.0, 2.0], [-560.0, -120.0, -10.0]]
    )
    original = xyz.copy()
    points = photography.extent(xyz, [0.0, -0.5, 0.866025], 225.0)
    for t in np.linspace(0, 1, 17):
        eye, target, fov = photography.aerial(points, t, aspect)
        x, y, z, q = photography.project(dict(eye=eye, target=target, fov=fov), points, aspect)
        assert np.min(z) > 0
        assert np.min(np.minimum(x, 1 - x) - assets.RADIUS * q / aspect) > 0.05
        assert np.min(np.minimum(y, 1 - y) - assets.RADIUS * q) > 0.05
    np.testing.assert_array_equal(xyz, original)


def test_camera_on_ground_or_tower_or_near_other_pivot_is_not_certified():
    sc = SimpleNamespace(
        xyz=np.array([[100.0, 100.0, 4.62]]), data={"receiver": dict(bottom=192.155, height=15.69)}
    )
    frames = [
        dict(eye=pt, target=[1, 0, 0], fov=46, frame=i + 1, camera="P1")
        for i, pt in enumerate([[11, 14, -1], [0, 2, 120], [101, 102, 4.8], [90.0, 130.0, 10.0]])
    ]
    assert photography.review_path(sc, frames, np.zeros((129, 129)))["P1"]["collisions"] == [1, 2, 3]
    assert photography.visible_detail(sc, [dict(frames[-1], focus=0)], 1280, maximum=0).tolist() == [2]


@pytest.mark.parametrize("cell", [0, 191, 192 * 47, 192 * 48 - 1, 2694, 192 * 15 + 162])
def test_offline_cylinder_at_north_seam_and_selected_display_grid(cell):
    grid = (48, 192)
    rec = dict(radius=7.075, bottom=192.155, height=15.69)
    panels = [f"E{i}" for i in range(1, 9)] + [f"W{i}" for i in reversed(range(1, 9))]
    mark = photography.target_location(rec, panels, grid, cell)
    look = lambda r: photography.axis(mark["az_deg"], r, mark["z_m"])
    row = dict(eye=look(28), target=look(rec["radius"]), fov=40.0)
    mask = np.zeros((97, 163), bool)
    mask[48, 81] = True
    ys, xs, got = film_layers.receiver_pixels(row, rec, grid, mask)
    assert (ys[0], xs[0], got[0]) == (48, 81, cell)
    assert len(film_layers.receiver_pixels(row, rec, grid, np.zeros_like(mask, dtype=bool))[-1]) == 0


def test_palette_exact_zero_saturation_and_unknown_replacement():
    assert rgb("margin", [0.0])[0].tolist() == [255, 201, 101]
    for mode, (lo, hi) in COLOR_BOOK["scales"].items():
        rows = rgb(mode, [lo - 1, lo, hi, hi + 1, np.nan])
        np.testing.assert_array_equal(rows[0], rows[1])
        np.testing.assert_array_equal(rows[2], rows[3])
        assert rows[-1].tolist() == COLOR_BOOK["missing"]


def test_probe_selection_includes_each_custom_segment_and_both_sides_of_change():
    frames = [
        dict(
            frame=i + 1,
            shot=i // 11,
            camera=f"P{i // 11 + 1}",
            plan=("start" if i < 28 else "alt"),
            online=30,
            mw=100.0,
            fd=(222.0 if i == 17 else 200.0),
            sim_s=i / 24.0,
        )
        for i in range(165)
    ]
    sample = photography.samples(frames)
    assert {r["shot"] for r in sample} == set(range(15))
    assert {1, 18, 28, 29, 165} <= {r["probeSourceFrame"] for r in sample}
    assert all(v["sim_s"] == frames[v["probeSourceFrame"] - 1]["sim_s"] for v in sample)
    assert [v["frame"] for v in sample] == list(range(1, len(sample) + 1))


def test_custom_ray_programme_respects_real_state_and_global_off():
    scene = SimpleNamespace(
        data={"ids": [100, 102, 204]}, available=np.array([1, 1, 0], bool), sun=np.array([0.0, 0.0, 1.0])
    )
    row = dict(action=0, focus=0, camera="P1")
    policy = dict(film_options.RAYS, incident=True, reflected=True, selected=True, count=3)
    power = (np.ones(3), np.ones(3))
    f = dict(mask=np.array([True, False, True]), dni=np.array([800.0, 800.0, 800.0]))
    call = lambda opt: photography.ray_indices(scene, f, row, opt, power)
    assert call(policy) == {0}
    assert not call(dict(policy, incident=False, reflected=False))
    assert not call(dict(policy, count=0, selected=False))
    f["dni"][0] = 0.0
    assert not call(policy)
    f["dni"][0] = 800.0
    power[0][0] = 0.0
    assert not call(policy)


@pytest.mark.parametrize(
    "key,val",
    [
        ("focusId", "not-in-source"),
        ("face", "invented"),
        ("receiverCell", 43032),
        ("receiverCell", True),
        ("layer", "bad"),
        ("budgetSeconds", -1),
        ("budgetSeconds", True),
        ("saltPaths", 1),
        ("rays", {}),
        ("rays", dict(film_options.RAYS, count=97)),
        ("rays", dict(film_options.RAYS, opacity=np.nan)),
    ],
)
def test_render_options_do_not_accept_different_clock_or_invalid_cell(key, val):
    scene = SimpleNamespace(data=dict(ids=["0", "011"], grid=(48, 192)))
    with pytest.raises(ValueError):
        film_options.appearance({key: val}, scene)


def test_budget_invalidation_ignores_only_operational_paths_and_time_cap():
    task = dict(
        id="A",
        sha="v1",
        width=1280,
        samples=8,
        focusId="0",
        budgetSeconds=60,
        root="/internal",
        layer="material",
        pipeline={"signature": "one"},
        rays=film_options.RAYS,
    )
    baseline = studio.sample_settings(task)
    assert baseline == studio.sample_settings(dict(task, budgetSeconds=600, root="/relocated"))
    for key, value in dict(
        sha="changed",
        width=3840,
        samples=24,
        focusId="011",
        layer="margin",
        rays=dict(film_options.RAYS, incident=True),
        pipeline={"signature": "two"},
        path=[1, 2],
        fps=12,
        start=50,
        cameras=["8"],
        receiverCell=0,
    ).items():
        assert baseline != studio.sample_settings({**task, key: value})


def test_checkpoint_pair_must_match_source_frame_and_pixels(tmp_path):
    raw = tmp_path / "raw" / "000001.png"
    cover = tmp_path / "coverage" / "screen-000001.png"
    stamp = raw.with_suffix(".sha256")
    for path, mode in ((raw, "RGB"), (cover, "L")):
        path.parent.mkdir()
        Image.new(mode, (160, 90)).save(path)
    verify = lambda **kw: film_budget.complete(tmp_path, 1, 160, "job-1", **kw)
    assert not verify()
    stamp.write_text(assets.frame_seal(tmp_path, 1, "job-1"))
    assert verify()
    assert not film_budget.complete(tmp_path, 1, 160, "job-2")
    assert not film_budget.complete(tmp_path, 1, 1920, "job-1")
    Image.new("L", (160, 90), 255).save(cover)
    assert not verify()
    assert not verify(repair=True)
    assert not any(p.exists() for p in [raw, cover, stamp])


def test_parallel_budget_counts_cold_frame_once_per_process(tmp_path):
    for name in ("editable.blend", "clock.json", "frames.csv"):
        (tmp_path / name).write_bytes(b"x")
    for i in range(2):
        (tmp_path / f"probe-{i}.log").write_text(
            f"APS_DEVICE CUDA{i}\nAPS_FRAME {i + 1} 5.000\nAPS_FRAME {i + 3} 1.000\n"
        )
    rows = [dict(shot=0, camera="1", frame=i + 1) for i in range(7)]
    info = film_budget.budget(
        tmp_path,
        dict(case="x", task=dict(branch="aps", style="custom"), quality="preview"),
        rows[:4],
        rows,
        dict(active=[1, 2], buildSeconds=2, verifySeconds=1, clockSha="sha", fallback=False),
        [],
        4.0,
    )
    # Fixed 3 + longer lane (one cold + three ordinary) + encoding 7.
    assert info["estimatedSeconds"] == pytest.approx(18.0)
    assert info["upperSeconds"] == pytest.approx(19.75)
    assert info["coldOnly"] == []
