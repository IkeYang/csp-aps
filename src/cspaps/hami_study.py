#!/usr/bin/env python3
"""Run the Hami phase I single-state APS search and cloud control replay."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cspaps import sun
from cspaps.clouds import Cloud, CloudField
from cspaps.config import load_case
from cspaps.field import build_field
from cspaps.hami_files import REPLAY_FILES, STATIC_FILES, result_digest
from cspaps.hami import (
    FieldModel, GRID_RESERVE, N_RINGS, PANEL_INDEX,
    PANEL_NAMES, PATH_INDEX, RATED_FLOW, SALT_CP_J_KG_K, SALT_OUTLET_DESIGN_C,
    SERIES_PATHS, Beams, afd_feasible, beams_at, branch_caps, joint_operating_status,
    max_afd_ratio, optimize_load, outlet_peaks, panel_heat, series_thermal_state, transient_budget,
    THERMAL_SAMPLE_S, THERMAL_RESERVE_C, salt_temperatures,
)
from cspaps.receiver import build_grid

ROOT = Path(__file__).resolve().parents[2]
CASE_PATH = ROOT / "cases" / "hami_phase1" / "case.yaml"
DEFAULT_OUTPUT = ROOT / "results" / "hami_aps"
OPERATING_GRID = (192, 48)
FINE_GRID = (384, 96)
DT = 15
DURATION = 660
CLEAR_AT = 300
INVENTORY_KG = 2000.
INVENTORY_CASES_KG = (1500., 1750., INVENTORY_KG, 2250., 2500.)
PUMP_RAMP = 0.8
TIME_STEP_AZ = .5
TIME_STEP_Z = .5
MOVE_THRESHOLD_MW = .045
DEFAULT_TIME = "2026-06-21 13:42"
DEFAULT_DNI = 800.


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"空数据表 {path.name}")
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def static_patterns(model):
    """A restricted coordinated library, one common point per panel, never per mirror."""
    labels, poses = ["center"], [model.middle.copy()]
    sign = np.where(np.arange(16) % 2 == 0, -1., 1.)
    # Smaller elevation differences on the less dense southern half.
    north = np.cos(np.radians(model.middle[:, 0] - model.rec.panel_start_azimuth_deg))
    for height, taper in [(1.5, .0), (2.5, .0), (3., .0), (3.5, .0), (4., .0),
                          (3., .45), (3.5, .45), (4., .45), (4.5, .45)]:
        for az in (-2., 0., 2.):
            aim = model.middle.copy()
            aim[:, 1] += sign * height * (1 - taper * (1 - north) / 2)
            aim[:, 0] = (aim[:, 0] + az * np.sin(np.radians(aim[:, 0]))) % 360
            labels.append(f"h{height:g}_t{taper:g}_a{az:g}")
            poses.append(aim)
    return labels, np.array(poses)


def report_q(q, model, flows=RATED_FLOW):
    r = joint_operating_status(q, model.grid, flows, model.case.aps.safety_margin)
    path = r["thermal"]["branch_outlet_c"]
    return dict(absorbed_mw=sum(r["thermal"]["branch_heat_mw"].values()),
                peak_kw_m2=float(q.max() / 1000), max_afd_ratio=r["afd_ratio"],
                path_a_outlet_c=path["A"], path_b_outlet_c=path["B"],
                joint_pass=r["afd_feasible"] and r["thermal_feasible"])


def prefixed(prefix, values):
    return {prefix + key: v for key, v in values.items()}


def fingerprint(case_path):
    case = load_case(case_path)
    h = hashlib.sha256(case_path.read_bytes())
    h.update(case.resolve(case.field.layout_file).read_bytes())
    return h.hexdigest()


def replay_cloud(model, target, scenario):
    """Synthetic moving ground footprint and an abrupt loss/recovery of DNI."""
    p = model.indices[target]
    xy = model.field.xyz[p, :2].mean(axis=0)
    radial = xy - model.rec.center[:2]
    radial /= np.linalg.norm(radial)
    if scenario == "moving":
        velocity = -3.1 * radial + .75 * np.array([radial[1], -radial[0]])
        xy = xy - 270 * velocity
        return Cloud(*xy, 240., .19, *velocity, 85.)
    if scenario == "sudden":
        return Cloud(*xy, 450., .10, 0., 0., 70., t_start_s=75, t_end_s=CLEAR_AT)
    raise ValueError(scenario)


def setpoint_options(base, previous, trans, step):
    """Rate-limited trial motion. Recover the static point when illumination returns."""
    if step == 0:
        return [base.copy()]
    limits = np.array([TIME_STEP_AZ, TIME_STEP_Z])
    if trans > .999:
        return [previous + np.clip(base - previous, -limits, limits)]
    options = [previous.copy()]
    for da in (-limits[0], 0, limits[0]):
        for dz in (-limits[1], 0, limits[1]):
            candidate = previous + [da, dz]
            if (da or dz) and (np.abs(candidate - base) <= [3., 2.]).all():
                options.append(candidate)
    return options


def operating_metric(model, q, target, base, aim):
    """MW-equivalent merit used only for ranking feasible candidates."""
    heat = panel_heat(q, model.grid)
    power = heat.sum()
    local = q[model.grid.panel == target]
    cv = local.std() / max(1., local.mean())
    mismatch = abs(np.diff(heat[PATH_INDEX].sum(axis=1))[0])
    distance = np.hypot(aim[1] - base[1], model.rec.radius * np.radians(aim[0] - base[0]))
    return power - .02 * heat[target] * cv - .005 * mismatch - .01 * distance


def choose_setpoint(model, full, candidates, target, base, vector, dni, flows, transient):
    """Reuse the other 15 sectors; screen the best local alternatives as real mirror masks."""
    idx = model.indices[target]
    slice_g = slice(target * N_RINGS, (target + 1) * N_RINGS)
    b, maps = full
    margin = model.case.aps.safety_margin
    ranked = []
    work = maps.copy()
    for j, aim in enumerate(candidates):
        a = np.full(len(idx), aim[0])
        z = np.full(len(idx), aim[1])
        changed = beams_at(model.case, model.field.xyz[idx], a, z, vector, dni[idx])
        sector = changed.grouped(model.grid, model.group[idx] % N_RINGS, N_RINGS)
        work[slice_g] = sector
        plan = optimize_load(work, model.grid, flows, margin, transient=transient)
        approx_q = plan.fraction @ work
        merit = operating_metric(model, approx_q, target, base, aim)
        ranked.append((merit, j, plan, changed, sector))
    # Reassess with actual integer mirror choices. Always include the hold option.
    trials = [ranked[0]] + sorted(ranked[1:], key=lambda e: -e[0])[:2]
    selected = None
    for _, j, plan, changed, sector in trials:
        a = candidates[j]
        trial = Beams(b.aim.copy(), b.t.copy(), b.sigma.copy(), b.power.copy())
        trial.aim[idx], trial.t[idx] = changed.aim, changed.t
        trial.power[idx], trial.sigma[idx] = changed.power, changed.sigma
        work[slice_g] = sector
        q, on = model.operate(trial, work, flows, plan, transient=transient)
        merit = operating_metric(model, q, target, base, a)
        if selected is None or merit > selected[0] + MOVE_THRESHOLD_MW:
            selected = merit, a, q, on, trial
    return selected[1:]


def replay_one(pose, start, target, scenario, model, reference_dni):
    times = pd.date_range(start, periods=DURATION // DT + 1, freq=f"{DT}s")
    elev, solar_az = sun.solar_position(times, model.case.site)
    daylight = sun.dni(elev, model.case.sun, model.case.site)
    if np.any(daylight <= 0):
        raise ValueError("请选择整段回放都在日照范围内的工况")
    daylight *= reference_dni / daylight[0]
    cloud = replay_cloud(model, target, scenario)
    weather = CloudField([cloud], start)
    grid = model.grid
    fine = build_grid(model.rec, *FINE_GRID)
    previous = pose[target].copy()
    last_salt = {kind: {m: None for m in INVENTORY_CASES_KG} for kind in ("static", "dynamic")}
    prev_mask = {"static": None, "dynamic": None}
    frames, series, q_history, masks = [], [], [], []
    flows = np.array([RATED_FLOW, RATED_FLOW])
    for step, (t, el, az, sky) in enumerate(zip(times, elev, solar_az, daylight)):
        seconds = step * DT
        vector = sun.sun_vector(el, az)
        tau = weather.transmittance(model.field.xyz[:, :2], t)
        trans = float(tau[model.indices[target]].mean())
        dni = sky * tau
        b, maps = model.response(pose, vector, dni)
        plan = optimize_load(maps, grid, margin=model.case.aps.safety_margin)
        requested = np.clip(plan.heat[PATH_INDEX].sum(axis=1) / branch_caps(RATED_FLOW) *
                            RATED_FLOW * 1.025, .25 * RATED_FLOW, RATED_FLOW)
        # Matched pump command is driven by the common static optical baseline.
        flows = flows + np.clip(requested - flows, -PUMP_RAMP * DT, PUMP_RAMP * DT) if step else requested
        budgets = {
            kind: np.concatenate([transient_budget(flows, old, DT, mass)
                                  for mass, old in scenarios.items()]) if step else None
            for kind, scenarios in last_salt.items()
        }
        qs, ons = model.operate(b, maps, flows, transient=budgets["static"])
        options = setpoint_options(pose[target], previous, trans, step)
        if len(options) == 1 and np.allclose(options[0], pose[target]):
            aim, selected = pose[target], b
            qd, ond = model.operate(b, maps, flows, transient=budgets["dynamic"])
        else:
            aim, qd, ond, selected = choose_setpoint(model, (b, maps), options, target,
                                                    pose[target], vector, dni, flows, budgets["dynamic"])
        present = ((cloud.t_start_s is None or seconds >= cloud.t_start_s)
                   and (cloud.t_end_s is None or seconds < cloud.t_end_s))
        row = dict(scenario=scenario, seconds=seconds, local_time=t.isoformat(), panel=PANEL_NAMES[target],
                   sun_el_deg=el, sun_az_deg=az, sky_dni_w_m2=sky, transmittance=trans,
                   cloud_active=present, cloud_x=cloud.x + cloud.vx * seconds,
                   cloud_y=cloud.y + cloud.vy * seconds, cloud_radius=cloud.radius, cloud_edge=cloud.edge,
                   cloud_transmittance=cloud.transmittance, base_azimuth_deg=pose[target, 0],
                   base_z_m=pose[target, 1], azimuth_deg=aim[0], z_m=aim[1],
                   setpoint_moved=bool(np.linalg.norm(aim - previous) > 1e-8),
                   requested_a_kg_s=requested[0], requested_b_kg_s=requested[1],
                   flow_a_kg_s=flows[0], flow_b_kg_s=flows[1],
                   uncurtailed_ratio=max_afd_ratio(maps.sum(axis=0), grid))
        for kind, q, on, beam in (("static", qs, ons, b), ("dynamic", qd, ond, selected)):
            state = series_thermal_state(q, grid, flows, last_salt[kind][INVENTORY_KG], DT, INVENTORY_KG)
            heat = panel_heat(q, grid)
            checks = {}
            for mass, old in last_salt[kind].items():
                checks[mass] = outlet_peaks(heat, flows, old, DT, mass)
                last_salt[kind][mass] = salt_temperatures(heat, flows, old, DT, mass)
            peaks, peak_at = checks[INVENTORY_KG]
            worst_mass = max(checks, key=lambda m: checks[m][0].max())
            worst, worst_at = checks[worst_mass]
            steady = report_q(q, model, flows)
            for item in state["panel_rows"]:
                series.append(dict(scenario=scenario, seconds=seconds, operating_state=kind, **item))
            screen = q[grid.panel == target]
            changes = int(np.count_nonzero(prev_mask[kind] != on)) if step else 0
            prev_mask[kind] = on
            # A separate denser surface check on the chosen integer state.
            real = Beams(beam.aim, beam.t, beam.sigma, beam.power * on)
            fine_q = real.grouped(fine, np.zeros(len(on), dtype=np.int64), 1)[0]
            fine_ratio = max_afd_ratio(fine_q, fine)
            row.update(prefixed(kind + "_", dict(
                mw=steady["absorbed_mw"], peak_kw_m2=steady["peak_kw_m2"],
                afd_ratio=steady["max_afd_ratio"], fine_afd_ratio=fine_ratio,
                cv=screen.std() / max(screen.mean(), 1.), required_flow_kg_s=state["required_total_flow_kg_s"],
                path_a_outlet_c=state["branch_outlet_c"]["A"], path_b_outlet_c=state["branch_outlet_c"]["B"],
                max_path_outlet_c=max(state["branch_outlet_c"].values()),
                interval_peak_c=float(peaks.max()), peak_offset_s=float(peak_at[peaks.argmax()]),
                peak_branch=("A", "B")[peaks.argmax()],
                inventory_peak_c=float(worst.max()), peak_inventory_kg=worst_mass,
                inventory_peak_offset_s=float(worst_at[worst.argmax()]),
                inventory_peak_branch=("A", "B")[worst.argmax()],
                steady_a_c=steady["path_a_outlet_c"], steady_b_c=steady["path_b_outlet_c"],
                joint_pass=(steady["joint_pass"] and afd_feasible(fine_ratio, model.case.aps.safety_margin)
                            and worst.max() <= SALT_OUTLET_DESIGN_C + 1e-6),
                defocused_mirrors=int((~on).sum()), mask_changes=changes,
                online_target=int(on[model.indices[target]].sum()))))
        if not (row["dynamic_joint_pass"] and row["static_joint_pass"]):
            raise RuntimeError(f"{scenario} 在 {seconds} s 未通过 AFD 或支路校核，未发布方案")
        frames.append(row)
        q_history.append(np.array([qs, qd], dtype=np.float32))
        masks.append(np.packbits(np.array([ons, ond]), axis=1))
        previous = aim.copy()
        if step % 8 == 0:
            print(scenario, seconds, PANEL_NAMES[target], f"{trans:.1%}", aim,
                  f"ΔP={row['dynamic_mw'] - row['static_mw']:.3f} MW", flush=True)
    return frames, series, q_history, masks


def static_aps(model, start, dni):
    """Static operating point, same irradiance and salt constraints as frame zero."""
    el, az = sun.solar_position(pd.DatetimeIndex([start]), model.case.site)
    if el[0] <= 0 or not 0 < dni <= 1500:
        raise ValueError("请指定日照时刻和有效 DNI")
    vec = sun.sun_vector(el[0], az[0])
    labels, poses = static_patterns(model)
    trials = []
    for name, pose in zip(labels, poses):
        b, maps = model.response(pose, vec, dni)
        q, active = model.operate(b, maps)
        report = report_q(q, model)
        cv = float(q.std() / q.mean())
        objective = report["absorbed_mw"] * (1 - .02 * cv) - .003 * abs(
            report["path_a_outlet_c"] - report["path_b_outlet_c"])
        trials.append(dict(pattern=name, **report, cv=cv, objective_mw=objective,
                           defocused=int((~active).sum()), raw_ratio=max_afd_ratio(maps.sum(axis=0), model.grid)))
    feasible = [i for i, r in enumerate(trials) if r["joint_pass"]]
    if not feasible:
        raise RuntimeError("静态 APS 没有通过复核的点位组合")
    best = max(feasible, key=lambda i: trials[i]["objective_mw"])
    return poses[best], trials, best


def run_static(case_path, output, model, start, dni):
    pose, trials, best = static_aps(model, start, dni)
    el, az = sun.solar_position(pd.DatetimeIndex([start]), model.case.site)
    vector = sun.sun_vector(el[0], az[0])
    fine = build_grid(model.rec, *FINE_GRID)
    maps, masks, detail, comparisons = [], [], [], []
    for k, targets, label in [(best, pose, "aps"), (0, model.middle, "center")]:
        b, contributions = model.response(targets, vector, dni)
        q, active = model.operate(b, contributions)
        maps.append(q.astype(np.float32))
        masks.append(np.packbits(active))
        real = Beams(b.aim, b.t, b.sigma, b.power * active)
        fine_q = real.grouped(fine, np.zeros(len(active), dtype=np.int64), 1)[0]
        ratio = max_afd_ratio(fine_q, fine)
        if not afd_feasible(ratio, model.case.aps.safety_margin):
            raise RuntimeError(f"{label} 未通过细网格 AFD 校核")
        comparisons.append(dict(strategy=label, **trials[k], fine_afd_ratio=ratio))
        for row in series_thermal_state(q, model.grid)["panel_rows"]:
            detail.append(dict(strategy=label, **row))
    refs = []
    for p, panel in enumerate(PANEL_NAMES):
        refs.append(dict(panel=panel, sector=p + 1, mirrors=len(model.indices[p]),
                         azimuth_deg=float(pose[p, 0]), z_m=float(pose[p, 1]),
                         center_azimuth_deg=float(model.middle[p, 0]), center_z_m=float(model.middle[p, 1])))
    write_csv(output / "static.csv", refs)
    write_csv(output / "static_candidates.csv", trials)
    write_csv(output / "static_comparison.csv", comparisons)
    write_csv(output / "static_series_temperatures.csv", detail)
    meta = dict(time=start.isoformat(), dni=dni, sun_el_deg=el[0], sun_az_deg=az[0],
                mirrors=model.field.n, panels=PANEL_NAMES, paths=SERIES_PATHS,
                height=model.rec.height, diameter=model.rec.diameter, center=model.rec.center,
                panel_zero=model.rec.panel_start_azimuth_deg, grid=model.grid.shape, verification=FINE_GRID,
                incident_afd_kw_m2=model.rec.max_flux_kw_m2, margin=model.case.aps.safety_margin,
                extra_reserve=GRID_RESERVE, tracking_error_mrad=model.case.heliostat.tracking_error_mrad,
                inventory_kg=INVENTORY_KG, pump_ramp_kg_s2=PUMP_RAMP,
                thermal_model="exact_zoh", thermal_sample_s=THERMAL_SAMPLE_S,
                thermal_reserve_c=THERMAL_RESERVE_C, inventory_cases_kg=INVENTORY_CASES_KG,
                branch_design_flow=RATED_FLOW, salt_cp=SALT_CP_J_KG_K,
                dt_s=DT, duration_s=DURATION, source=fingerprint(case_path),
                layout_sha256=hashlib.sha256(model.case.resolve(model.case.field.layout_file).read_bytes()).hexdigest())
    (output / "case.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    np.savez_compressed(output / "static.npz", maps=np.array(maps), masks=np.array(masks),
                        mirror_ids=model.field.ids, sectors=model.sector, source=meta["source"],
                        digest=result_digest(output, STATIC_FILES))
    print("静态 APS", comparisons, flush=True)
    return pose


def run_dynamic(case_path, output, model, panel):
    meta = json.loads((output / "case.json").read_text(encoding="utf-8"))
    if meta["source"] != fingerprint(case_path):
        raise ValueError("参考点与当前镜位或参数不一致，请重算静态 APS")
    with np.load(output / "static.npz") as saved:
        if str(saved["digest"]) != result_digest(output, STATIC_FILES):
            raise ValueError("静态点位或工况文件已改变，请重算静态 APS")
    start = pd.Timestamp(meta["time"]).tz_convert(model.case.site.timezone)
    pose = pd.read_csv(output / "static.csv")[["azimuth_deg", "z_m"]].to_numpy()
    target = PANEL_INDEX[panel]
    frames, series, q_history, masks = [], [], [], []
    for scenario in ("moving", "sudden"):
        new = replay_one(pose, start, target, scenario, model, meta["dni"])
        for dst, src in zip((frames, series, q_history, masks), new):
            dst.extend(src)
    write_csv(output / "dynamic.csv", frames)
    write_csv(output / "dynamic_series_temperatures.csv", series)
    np.savez_compressed(output / "replay.npz", maps=np.array(q_history), masks=np.array(masks),
                        mirror_ids=model.field.ids, sectors=model.sector, source=meta["source"],
                        digest=result_digest(output, REPLAY_FILES))
    return frames


def solve(case_path, output, *, time=DEFAULT_TIME, dni=DEFAULT_DNI, panel="E2", phase="all"):
    """Use the same optical, AFD and two-circuit thermal solver for every Hami entry point."""
    if panel not in PANEL_INDEX or phase not in {"static", "dynamic", "all"}:
        raise ValueError("指定的调度扇区或计算阶段无效")
    output = Path(output)
    case_path = Path(case_path).resolve()
    case = load_case(case_path)
    output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        model = FieldModel(case, build_field(case), OPERATING_GRID)
        if phase != "dynamic":
            start = pd.Timestamp(time, tz=case.site.timezone)
            run_static(case_path, output, model, start, dni)
        if phase != "static":
            run_dynamic(case_path, output, model, panel)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=CASE_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--time", default=DEFAULT_TIME, help="本地时刻 YYYY-MM-DD HH:MM")
    parser.add_argument("--dni", type=float, default=DEFAULT_DNI, help="初始直射辐照度 W/m²")
    parser.add_argument("--panel", choices=PANEL_NAMES, default="E2")
    parser.add_argument("--phase", choices=["static", "dynamic", "all"], default="all")
    args = parser.parse_args()
    solve(args.case, args.output, time=args.time, dni=args.dni, panel=args.panel, phase=args.phase)


if __name__ == "__main__":
    main()
