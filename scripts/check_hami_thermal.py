#!/usr/bin/env python3
"""Independent ODE audit of every Hami salt segment and peak under a held command."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from cspaps.hami_files import REPLAY_FILES, result_digest

DEFAULT = Path(__file__).resolve().parents[1] / "results" / "hami_aps"


def check(folder):
    with np.load(folder / "replay.npz") as data:
        if str(data["digest"]) != result_digest(folder, REPLAY_FILES):
            raise ValueError("回放与盐温记录不一致")
    meta = json.loads((folder / "case.json").read_text(encoding="utf-8"))
    states = pd.read_csv(folder / "dynamic_series_temperatures.csv")
    commands = pd.read_csv(folder / "dynamic.csv").set_index(["scenario", "seconds"])
    cp, dt = meta["salt_cp"], meta["dt_s"]
    results = []
    for (scenario, policy), group in states.groupby(["scenario", "operating_state"]):
        for factor in np.linspace(.75, 1.25, 9):
            mass = meta["inventory_kg"]*factor
            old = None
            for sec, rows in group.groupby("seconds"):
                train = rows.sort_values(["branch", "order"])
                flow = train.mass_flow_kg_s.to_numpy().reshape(2, 8)
                q = train.heat_mw.to_numpy().reshape(2, 8)*1e6/cp
                if old is None:
                    old = (290.+np.cumsum(q/flow, axis=1)).ravel()

                def model(t, state):
                    current = state.reshape(2, 8)
                    upstream = np.column_stack((np.full(2, 290.), current[:, :-1]))
                    return ((flow*(upstream-current)+q)/mass).ravel()

                sol = solve_ivp(model, (0, dt), old, method="DOP853", rtol=1e-11, atol=1e-10,
                                t_eval=np.linspace(0, dt, round(dt/.025)+1))
                if not sol.success:
                    raise RuntimeError(sol.message)
                old = sol.y[:, -1]
                peak = float(sol.y[[7,15]].max())
                end_error = float(np.max(np.abs(old-train.salt_outlet_c.to_numpy())))
                ref = commands.loc[(scenario, sec), policy+"_interval_peak_c"]
                if (mass in meta.get("inventory_cases_kg", []) and
                        peak > commands.loc[(scenario,sec), policy+"_inventory_peak_c"] + 1e-5):
                    raise ValueError("盐库存分档约束与独立校核记录不符")
                results.append(dict(scenario=scenario, policy=policy, inventory_kg=mass,
                                    seconds=sec, peak_c=peak, outlet_change_c=end_error,
                                    peak_change_c=abs(peak-ref)))
                if factor == 1. and (end_error > 1e-5 or abs(peak-ref) > 2e-4 or peak > 565.000001):
                    raise RuntimeError(f"求解器与独立热工校核不一致 {scenario} {policy} {sec}")
    table = pd.DataFrame(results)
    table.to_csv(folder / "thermal_audit.csv", index=False, encoding="utf-8-sig")
    print(table.groupby(["scenario", "policy", "inventory_kg"])[
        ["peak_c", "outlet_change_c", "peak_change_c"]].max().round(7).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT)
    check(parser.parse_args().input)
