import numpy as np
import pytest

from cspaps.hami import (
    SERIES_PATHS, SALT_CP_J_KG_K, SALT_OUTLET_DESIGN_C, RATED_FLOW, PATH_INDEX,
    afd_feasible, joint_operating_status, local_grid, make_aims, optimize_load,
    max_afd_ratio, series_thermal_state, PANEL_INDEX, salt_temperatures, transient_budget,
    beams_at, sector_centres, panel_heat, outlet_peaks,
)
from cspaps.config import load_case
from cspaps.receiver import build_grid, surface_point
from cspaps.sun import sun_vector
from cspaps.hami_study import setpoint_options


def test_local_grid_carries_per_point_afd_and_adjacent_panels():
    case = load_case("cases/hami_phase1/case.yaml")
    grid = local_grid(case, 0)
    assert grid.limit.shape == (grid.points.shape[0],)
    assert np.allclose(grid.limit, 1_000_000.0)
    assert set(np.unique(grid.panel)) == {0, 1, 15}
    assert max_afd_ratio(np.full(grid.limit.size, 950_000.0), grid) == 0.95


def test_one_target_per_sector_and_ideal_central_ray_with_finite_spot():
    case = load_case("cases/hami_phase1/case.yaml")
    rec = case.receiver
    targets = np.column_stack([sector_centres(rec), np.full(16, rec.center[2])])
    targets[1] += [1, 2]
    az, z = make_aims(case, np.array([1, 1, 15]), targets)
    assert az[0] == az[1] and z[0] == z[1]
    xyz = np.array([[260., 400., 3.], [180., 330., 4.], [-60., 251., -5.]])
    solar = sun_vector(64., 175.)
    b = beams_at(case, xyz, az, z, solar, 800.)
    normal = solar + b.t
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    reflected = 2 * (normal @ solar)[:, None] * normal - solar
    hit = xyz + reflected * np.linalg.norm(b.aim - xyz, axis=1)[:, None]
    np.testing.assert_allclose(hit, surface_point(rec, az, z), atol=1e-10)
    assert np.all(b.sigma > 0) and case.heliostat.tracking_error_mrad == 0
    grid = build_grid(rec, 64, 16)
    q = b.grouped(grid, np.array([0, 0, 1]), 2).sum(axis=0)
    # The reference footprint evaluates exp in float32. The recurrence uses float64.
    np.testing.assert_allclose(q, b.at(grid, np.arange(len(q))).sum(axis=0), rtol=5e-7, atol=1e-5)
    targets[1, 0] = targets[2, 0]
    with pytest.raises(ValueError):
        make_aims(case, np.array([1]), targets)


def test_dynamic_setpoint_is_rate_limited_and_returns_to_baseline():
    base = np.array([34.9, 203.4])
    previous = base + [3., -2.]
    options = setpoint_options(base, previous, 0.5, 1)
    assert np.all(np.abs(np.array(options) - previous) <= .500001)
    assert np.all(np.abs(np.array(options) - base) <= [3., 2.])
    for step in range(1, 7):
        previous, = setpoint_options(base, previous, 1., step)
    np.testing.assert_allclose(previous, base)



def test_afd_margin_is_a_hard_feasibility_boundary():
    assert afd_feasible(0.95)
    assert not afd_feasible(0.9501)
    assert afd_feasible(0.90, margin=0.1)


def test_hami_series_heat_balance_matches_design_point():
    case = load_case("cases/hami_phase1/case.yaml")

    grid = build_grid(case.receiver, n_azimuth=128, n_height=32)
    alpha_area = np.sum(grid.alpha) * grid.cell_area
    flux = np.full(grid.points.shape[0], 356e6 / alpha_area)
    state = series_thermal_state(flux, grid)
    assert SERIES_PATHS["A"] == ("E1", "E2", "E3", "E4", "W5", "W6", "W7", "W8")
    assert SERIES_PATHS["B"] == ("W1", "W2", "W3", "W4", "E5", "E6", "E7", "E8")
    assert abs(SALT_CP_J_KG_K - 1516.6) < 0.1
    assert abs(state["branch_outlet_c"]["A"] - SALT_OUTLET_DESIGN_C) < 0.1
    assert abs(state["branch_outlet_c"]["B"] - SALT_OUTLET_DESIGN_C) < 0.1
    assert abs(state["required_total_flow_kg_s"] - 853.6) < 1e-6
    assert len(state["panel_rows"]) == 16


def test_joint_screen_flags_hot_serial_branch_even_when_afd_passes():
    case = load_case("cases/hami_phase1/case.yaml")

    grid = build_grid(case.receiver, n_azimuth=128, n_height=32)
    path_a_indices = [PANEL_INDEX[name] for name in SERIES_PATHS["A"]]
    mask = np.isin(grid.panel, path_a_indices)
    flux = np.zeros(grid.points.shape[0])
    # Keep the branch below the provisional 950 kW/m² AFD boundary while
    # placing more than the rated 178 MW branch heat on path A.
    flux[mask] = 220e6 / (0.95 * mask.sum() * grid.cell_area)
    status = joint_operating_status(flux, grid)
    assert status["afd_feasible"]
    assert not status["thermal_feasible"]
    assert status["thermal"]["branch_heat_mw"]["A"] == pytest.approx(220.0)
    assert status["thermal"]["branch_outlet_c"]["A"] > SALT_OUTLET_DESIGN_C
def test_serial_crossover_and_inventory_conserve_energy():
    heat = np.zeros(16)
    heat[PANEL_INDEX["E4"]] = 16.
    old = np.full((2, 8), 290.)
    flows = np.array([300., 350.])
    out = salt_temperatures(heat, flows, old, 15., 2000.)
    np.testing.assert_array_equal(out[1], 290.)
    np.testing.assert_array_equal(out[0, :3], 290.)
    assert out[0, 3] > out[0, 4] > out[0, -1] > 290.
    assert PATH_INDEX[0, 4] == PANEL_INDEX["W5"]
    # Integrate the enthalpy carried out at the *time-varying* outlet.
    from scipy.integrate import quad_vec
    integral, _ = quad_vec(lambda t: salt_temperatures(heat, flows, old, t, 2000.)[:, -1]-290., 0, 15.)
    balance = (flows * integral / 15. + 2000. / 15. * (out - old).sum(axis=1))
    np.testing.assert_allclose(balance * SALT_CP_J_KG_K / 1e6, [16., 0.], atol=1e-9)


def test_transient_budget_can_bind_when_steady_flow_and_afd_pass():
    case = load_case("cases/hami_phase1/case.yaml")
    grid = build_grid(case.receiver, 64, 16)
    previous = np.tile(np.linspace(330., 565., 8), (2, 1))
    flows = [RATED_FLOW, RATED_FLOW]
    weights = transient_budget(flows, previous, 15., 2000.)
    q = np.zeros(grid.points.shape[0])
    q[np.isin(grid.panel, PATH_INDEX[0, -3:])] = 900000.
    heat = panel_heat(q, grid)
    assert joint_operating_status(q, grid, flows)["thermal_feasible"]
    raw_peak, _ = outlet_peaks(heat, flows, previous, 15., 2000.)
    assert raw_peak[0] > 565.
    plan = optimize_load(q[None, :], grid, flows, transient=weights)
    assert 0 < plan.fraction[0] < 1.
    outlet = salt_temperatures(plan.heat, flows, previous, 15., 2000.)
    assert outlet[0, -1] <= 565.
    peaks, _ = outlet_peaks(plan.heat, flows, previous, 15., 2000.)
    assert peaks[0] <= 565.000001
    assert outlet[1, -1] < 565.


def test_interior_peak_between_frames_matches_independent_ode_solution():
    from scipy.integrate import solve_ivp

    m = np.array([388., 402.])
    old = np.array([[325., 357., 396., 445., 480., 509., 551., 560.],
                    [315., 350., 381., 405., 450., 485., 530., 544.]])
    heat = np.zeros(16)
    heat[PATH_INDEX[0, -1]] = 15.
    heat[PATH_INDEX[1]] = 16.
    def derivative(t, values):
        out = values.reshape(2, 8)
        inlet = np.column_stack((np.full(2, 290.), out[:, :-1]))
        q = heat[PATH_INDEX] * 1e6 / SALT_CP_J_KG_K
        return ((m[:, None]*(inlet-out)+q)/2000.).ravel()
    result = solve_ivp(derivative, (0., 15.), old.ravel(), t_eval=np.linspace(0., 15., 3001),
                       rtol=1.e-11, atol=1.e-11)
    assert result.success
    out = salt_temperatures(heat, m, old, 15., 2000.)
    np.testing.assert_allclose(result.y[:, -1].reshape(2, 8), out, atol=2.e-7)
    peaks, times = outlet_peaks(heat, m, old, 15., 2000.)
    np.testing.assert_allclose(peaks, result.y[[7,15], :].max(axis=1), atol=1.e-5)
    assert 0 < times[0] < 15
    assert peaks[0] > max(old[0, -1], out[0, -1])


def test_local_afd_with_high_flux_crossing_panel_boundary_forces_defocus():
    case = load_case("cases/hami_phase1/case.yaml")
    grid = build_grid(case.receiver, 64, 16)
    grid.limit[2] = 320000.
    maps = np.zeros((2, len(grid.limit)))
    maps[0, :3] = 200000.
    maps[1, 2:6] = 300000.
    plan = optimize_load(maps, grid, margin=.05, reserve=0.)
    delivered = plan.fraction @ maps
    assert max_afd_ratio(delivered, grid) == pytest.approx(.95)
    assert delivered[2] == pytest.approx(304000.)
    assert plan.power == pytest.approx(panel_heat(delivered, grid).sum())
