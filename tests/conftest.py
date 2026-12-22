from pathlib import Path

import pytest

from cspaps import case_from_dict, load_case

ROOT = Path(__file__).resolve().parents[1]


def small_case_dict() -> dict:
    return {
        "name": "tiny",
        "site": {"latitude": 40.0, "longitude": 94.7, "elevation_m": 1200, "timezone": "Asia/Shanghai"},
        "receiver": {"center": [0, 0, 60], "diameter": 6.0, "height": 6.0,
                     "n_azimuth": 36, "n_height": 12, "max_flux_kw_m2": 1000},
        "heliostat": {"width": 6.0, "height": 6.0, "pivot_height": 4.0},
        "field": {
            "generator": {"type": "radial_staggered", "r_min": 40, "r_max": 110},
            "exclusion_radius": 40,
        },
        "shading": {"n_points": 6},
        "aps": {"auto_grid": False},  # keep the tests fast; verification still guards feasibility
        "annual": {"time_step_min": 120, "n_sun_bins": 12},
        "realtime": {"start": "2025-06-21 12:30", "duration_min": 3, "step_s": 60,
                     "random_clouds": {"n": 2, "seed": 1, "radius_m": [40, 60], "speed_m_s": 6}},
        "layout_opt": {"n_heliostats": 120, "maxiter": 1, "popsize": 2, "refine_top": 1,
                       "n_sun_bins": 6, "shading_points": 4, "workers": 1, "polish_rounds": 1,
                       # the control variate (a full-year centre-aim pass per layout) costs more than the few APS
                       # scenarios of these tiny cases; its own tests switch it on
                       "control_variate": False},
        "scenarios": {"source": "weather", "n_scenarios": 3},  # formal layout ranking: keep the per-scenario APS runs few
        "mcrt": {"rays_per_heliostat": 400},
    }


@pytest.fixture
def small_case():
    return case_from_dict(small_case_dict(), base_dir=ROOT)


@pytest.fixture
def example_case():
    return load_case(ROOT / "cases" / "example.yaml")


def pytest_addoption(parser):
    parser.addoption("--hami-data", choices=("auto", "sample", "full"), default="auto",
                     help="哈密测试资料。full 强制真实本地包，sample 强制隔离合成数据")


def pytest_configure(config):
    """Select an explicit dataset before collection imports V3/V4 path constants."""
    import os
    from tempfile import TemporaryDirectory
    from cspaps.hami_v5.synthetic import ensure, environment
    config.addinivalue_line("markers", "hami_archive: numerical fingerprint of the private sealed Hami archive")
    selection = config.getoption("--hami-data")
    v4 = Path(os.getenv("HAMI_V4_OUT",ROOT/"results/hami_v4"))
    v3 = Path(os.getenv("HAMI_V3_OUT",ROOT/"results/hami_v3"))
    required = [v4/"days/DAY-20261219-010636-684dee/schedule.zip",
                v4/"days/DAY-20261219-010636-684dee/schedule.sha.json",
                v3/"B00-original/static.npz", v3/"B00-original/replay.npz",
                v3/"cases/B00/cases/hami_phase1/layout.csv",
                v3/"cases/B00/cases/hami_phase1/kks_map.csv",
                v4/"showcase.json",v3/"static/B-S3-P0/static.npz",
                ROOT/"results/hami_v5/prebuilt/examples/runs/V5-EARLY6/manifest.json"]
    missing = [p.name for p in required if not p.is_file()]
    if selection == "full" and (missing or os.getenv("HAMI_V5_SYNTHETIC")):
        raise pytest.UsageError("完整包模式要求本地资料和封存案例，缺失或示例环境 " + ", ".join(missing))
    config.hami_sample = selection == "sample" or (selection == "auto" and len(missing) == len(required))
    if config.hami_sample:
        folder = TemporaryDirectory(prefix="hami-test-")
        config.add_cleanup(folder.cleanup)
        root = Path(folder.name)/"data"
        ensure(root)
        env = pytest.MonkeyPatch()
        config.add_cleanup(env.undo)
        for name,value in environment(root).items():
            env.setenv(name, value)


def pytest_collection_modifyitems(config, items):
    if config.hami_sample:
        private = pytest.mark.skip(reason="依赖哈密本地封存数值或原案例版本，使用 --hami-data=full 验证")
        for item in items:
            if item.get_closest_marker("hami_archive"):
                item.add_marker(private)
