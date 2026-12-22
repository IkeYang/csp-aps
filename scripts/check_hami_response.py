#!/usr/bin/env python3
"""Replay one delayed cloud-clearing action. Subsequent APS and pump commands stay fixed."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cspaps import load_case
from cspaps.field import build_field
from cspaps.hami import (PANEL_NAMES, SALT_OUTLET_DESIGN_C, beams_at, make_aims,
                         outlet_peaks, panel_heat, salt_temperatures)
from cspaps.hami_files import checked_arrays
from cspaps.hami_study import CASE_PATH, DEFAULT_OUTPUT, fingerprint
from cspaps.receiver import build_grid
from cspaps.sun import sun_vector


def recovery_loads(folder, case_path, meta, frame, before, clear):
    """Reproject both command components under the same newly clear sunlight."""
    if meta["source"] != fingerprint(case_path):
        raise ValueError("工况参数已改变，请使用本批次对应的输入")
    case = load_case(case_path)
    field = build_field(case)
    _, masks, sectors = checked_arrays(folder, meta, case.resolve(case.field.layout_file),
                                       field.ids, dynamic=True)
    poses = pd.read_csv(folder / "static.csv")[["azimuth_deg", "z_m"]].to_numpy()
    inspect = build_grid(case.receiver, *meta["verification"])
    grid = build_grid(case.receiver, *reversed(meta["grid"]))
    group = np.zeros(field.n, dtype=np.int64)
    sun = sun_vector(clear.sun_el_deg, clear.sun_az_deg)
    variants = {}
    for label, point, mask in (("hold", before, before), ("aim_only", clear, before),
                               ("mask_only", before, clear), ("aps", clear, clear)):
        poses[PANEL_NAMES.index(clear.panel)] = [point.azimuth_deg, point.z_m]
        az, z = make_aims(case, sectors, poses)
        on = np.unpackbits(masks[mask.name, 1], count=field.n)
        rays = beams_at(case, field.xyz, az, z, sun, clear.sky_dni_w_m2 * on)
        ratio = rays.grouped(inspect, group, 1)[0] / inspect.limit
        heat = panel_heat(rays.grouped(grid, group, 1)[0], grid)
        variants[label] = (heat, float(ratio.max()), PANEL_NAMES[inspect.panel[ratio.argmax()]])
    heat, ratio, _ = variants["aps"]
    if not (np.allclose(heat, frame, atol=1.e-7, rtol=0)
            and abs(ratio - clear.dynamic_fine_afd_ratio) < 1.e-8):
        raise ValueError("清空后的逐镜回算与原 APS 记录不一致")
    return variants


def peaks(loads, flows, times, mass, step, event, early, delay):
    """Change only the first delay seconds at the event. Carry all eight states per path."""
    previous = None
    high = np.full(2, -np.inf)
    when = np.zeros(2)
    for t, q, flow in zip(times[:-1], loads, flows):
        segments = ((step, q),)
        if t == event:
            segments = ((delay, early), (step - delay, q))
        for duration, load in segments:
            if duration <= 0:
                continue
            if t >= event:
                y, at = outlet_peaks(load, flow, previous, duration, mass)
                when = np.where(y > high, t + at - event, when)
                high = np.maximum(high, y)
            previous = salt_temperatures(load, flow, previous, duration, mass)
            t += duration
    return high, when


def check(folder, case_path):
    folder, case_path = Path(folder), Path(case_path)
    meta = json.loads((folder / "case.json").read_text(encoding="utf-8"))
    commands = pd.read_csv(folder / "dynamic.csv")
    sudden = commands[commands.scenario == "sudden"]
    step = meta["dt_s"]
    times = sudden.seconds.to_numpy()
    states = pd.read_csv(folder / "dynamic_series_temperatures.csv")
    states = states[(states.scenario == "sudden") & (states.operating_state == "dynamic")]
    loads = states.pivot(index="seconds", columns="panel", values="heat_mw").loc[times, list(PANEL_NAMES)].to_numpy()
    flows = sudden[["flow_a_kg_s", "flow_b_kg_s"]].to_numpy()
    cloudy = sudden.cloud_active.to_numpy()
    event_idx, = np.flatnonzero(cloudy[:-1] & ~cloudy[1:]) + 1
    clear = sudden.iloc[event_idx]
    variants = recovery_loads(folder, case_path, meta, loads[event_idx], sudden.iloc[event_idx - 1], clear)
    after = sudden[(sudden.seconds >= clear.seconds) & (sudden.seconds < times[-1])]
    rows = []
    experiments = [("aps", 0)] + [("hold", d) for d in (1, 3, 5, 10) if d < step]
    experiments += [(option, step) for option in ("hold", "aim_only", "mask_only")]
    for option, delay in experiments:
        q, ratio, screen = variants[option]
        for mass in meta["inventory_cases_kg"]:
            high, at = peaks(loads, flows, times, mass, step, clear.seconds, q, delay)
            rows.append(dict(command=option, delay_s=delay, inventory_kg=mass, initial_mw=q.sum(),
                             initial_afd_ratio=ratio, peak_panel=screen, afd_pass=ratio <= 1-meta["margin"]+1e-9,
                             peak_a_c=high[0], peak_b_c=high[1], peak_c=max(high),
                             time_from_clear_s=at[high.argmax()],
                             outlet_pass=max(high) <= SALT_OUTLET_DESIGN_C+1.e-6))
    table = pd.DataFrame(rows)
    control = table[table.command == "aps"]
    if abs(control.peak_c.max() - after.dynamic_inventory_peak_c.max()) > 1.e-6:
        raise ValueError("零延时复算未重现五档出口峰温")
    table.to_csv(folder / "response_audit.csv", index=False, encoding="utf-8-sig")
    maximum = table.groupby(["command", "delay_s"], sort=False).peak_c.idxmax()
    print(table.loc[maximum].round(5).to_string(index=False))
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--case", type=Path, default=CASE_PATH)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        check(args.input, args.case)
