#!/usr/bin/env python3
"""Recompute the worst saved Hami APS masks on a 768 × 192 grid, including spillover."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cspaps import load_case
from cspaps.field import build_field
from cspaps.hami import beams_at, make_aims, max_afd_ratio, panel_heat
from cspaps.hami_files import checked_arrays
from cspaps.receiver import build_grid
from cspaps.sun import sun_vector

ROOT = Path(__file__).resolve().parents[1]


def check(folder, case_path):
    meta = json.loads((folder / "case.json").read_text())
    case = load_case(case_path)
    field = build_field(case)
    layout = case.resolve(case.field.layout_file)
    grid = build_grid(case.receiver, 768, 192)
    reference = pd.read_csv(folder / "static.csv")
    poses = reference[["azimuth_deg", "z_m"]].to_numpy()
    dynamic = pd.read_csv(folder / "dynamic.csv")
    rows = []
    for mode in ("static", "dynamic"):
        _, masks, sectors = checked_arrays(folder, meta, layout, field.ids, dynamic=mode == "dynamic")
        if mode == "static":
            records = pd.read_csv(folder / "static_comparison.csv")
        else:
            indices = set(dynamic.groupby("scenario").dynamic_fine_afd_ratio.idxmax())
            indices.update(dynamic.groupby("scenario").dynamic_inventory_peak_c.idxmax())
            indices.update(dynamic.index[(dynamic.scenario == "sudden") & (dynamic.seconds == 300)])
            records = dynamic.loc[sorted(indices)]
        for index, row in records.iterrows():
            targets = poses.copy()
            if mode == "static":
                if row.strategy == "center":
                    targets = reference[["center_azimuth_deg", "center_z_m"]].to_numpy()
                on = np.unpackbits(masks[index], count=field.n)
                vector = sun_vector(meta["sun_el_deg"], meta["sun_az_deg"])
                dni = meta["dni"]*on
                label, seconds = row.strategy, 0
                ref_ratio, power = row.fine_afd_ratio, row.absorbed_mw
            else:
                targets[meta["panels"].index(row.panel)] = [row.azimuth_deg, row.z_m]
                on = np.unpackbits(masks[index, 1], count=field.n)
                vector = sun_vector(row.sun_el_deg, row.sun_az_deg)
                dni = row.sky_dni_w_m2*on
                if row.cloud_active:
                    dist = np.linalg.norm(field.xyz[:, :2]-[row.cloud_x, row.cloud_y], axis=1)
                    v = np.clip((row.cloud_radius-dist)/row.cloud_edge+.5, 0., 1.)
                    dni *= 1.-(1.-row.cloud_transmittance)*v*v*(3-2*v)
                label, seconds = row.scenario, row.seconds
                ref_ratio, power = row.dynamic_fine_afd_ratio, row.dynamic_mw
            az, z = make_aims(case, sectors, targets)
            rays = beams_at(case, field.xyz, az, z, vector, dni)
            q = rays.grouped(grid, np.zeros(field.n, dtype=np.int64), 1)[0]
            ratio = max_afd_ratio(q, grid)
            peak = int(np.argmax(q/grid.limit))
            direct = float(rays.at(grid, np.array([peak])).sum())
            rows.append(dict(strategy=label, seconds=seconds, fine_ratio=ref_ratio, audit_ratio=ratio,
                             peak_panel=meta["panels"][grid.panel[peak]], peak_z_m=grid.cell_z[peak],
                             peak_azimuth_deg=grid.cell_az[peak], direct_error_w_m2=abs(direct-q[peak]),
                             power_mw=power, audit_power_mw=panel_heat(q, grid).sum()))
            if ratio > 1.-meta["margin"]+1.e-8 or abs(direct-q[peak]) > .5:
                raise RuntimeError(f"加密校核异常 {label} {seconds}")
    table = pd.DataFrame(rows)
    table.to_csv(folder / "flux_audit.csv", index=False, encoding="utf-8-sig")
    print(table.round(6).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results" / "hami_aps")
    parser.add_argument("--case", type=Path, default=ROOT / "cases" / "hami_phase1" / "case.yaml")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        check(args.input, args.case)
