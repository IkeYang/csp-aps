"""Subdivide time on the adjacent accepted / rejected E1 lists, preserving issued commands.
Compare sampled pump targets with a continuous-target DOP853 trace from check_hami_v4_boundary.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
from check_hami_v4_evidence import need

from cspaps.hami_v3.common import NOTE, csv_out, sha
from cspaps.hami_v4.exchange import load_scene
from cspaps.hami_v4.field import Control, prepare
from cspaps.hami_v4.inventory import inventories, tail_check
from cspaps.hami_v4.physics import environment, simulate
from cspaps.hami_v4.plans import solve_plan
from cspaps.hami_v4.resources import ensure_capacity, limit
from cspaps.hami_v4.spec import OUT, normalize, read, write


def main():
    limit()
    root = OUT / "validation/prefix"
    ensure_capacity(root, 4)
    data = read(root / "result.json")
    aux = read(root / "boundary.json")
    for fname, val in aux["files"].items():
        need(sha(root / fname) == val, "独立复核摘要")
    need(sha(root / "withdrawal-order.csv") == data["order"], "KKS 次序")
    table = pd.read_csv(root / "boundary.csv")
    order = pd.read_csv(root / "withdrawal-order.csv")
    rows = []
    for name, d in data["results"].items():
        scene = load_scene(OUT / "runs" / d["reference"], d["reference"])
        cfg, sc = normalize(scene.data["cfg"])
        plan = solve_plan(cfg, sc)
        need(plan.code == scene.data["static"]["plan_id"], "基准镜单变动")
        masks = [Control("base", plan.on, plan.pose, "静态")]
        nums = [d["prefix"] - 1, d["prefix"], d["reference_count"]]
        for n in nums:
            mask = plan.on & ~np.isin(plan.s.kks, order.kks.values[:n])
            masks.append(Control(f"fixed{n}", mask.copy(), plan.pose.copy(), "按 KKS 重放"))
        need(
            masks[2].plan == d["plan_id"]
            and np.array_equal(masks[3].on, scene.frame("aps", d["from_s"])["mask"]),
            "边界镜号未对应",
        )
        bank = prepare(plan, cfg, fixed=masks)
        for dt in [2.0**-i for i in range(9) if 2.0**-i <= cfg["dt"]]:
            settings = dict(cfg, dt=dt)
            view = SimpleNamespace(**{**vars(bank), "cfg": settings, "sky": replace(bank.sky, cfg=settings)})
            obs = environment(view, cfg["tail"])
            for model in inventories(view) if name == "G" else [view]:
                for i, n in enumerate(nums, 1):
                    events = [(d["from_s"], i), (d["to_s"], 0)]
                    res = simulate(model, obs, 0, cfg["tail"], 0, plan.temp, events, details=False)
                    incomplete, _ = tail_check(model, res, False)
                    m = res.summary
                    need(m["valid"] and not incomplete, "校核范围")
                    kg = model.cfg["inventory"]
                    ref = table.loc[(table.case == name) & (table.n == n) & (table.kg == kg)]
                    need(len(ref) == 1, "独立记录")
                    r = ref.iloc[0]
                    need(abs(m["energy"] - r.energy) < 1.0e-8, "能量积分与直接光斑不匹配")
                    rows.append(
                        dict(
                            case=name,
                            run=d["reference"],
                            n=n,
                            kg=kg,
                            dt=dt,
                            plan=masks[i].plan,
                            passed=m["passed"],
                            peak_a=m["peak_a"],
                            peak_b=m["peak_b"],
                            min_left=m["min_left"],
                            continuous_peak_a=r.peak_a,
                            continuous_peak_b=r.peak_b,
                            continuous_left=r.min_left,
                            delta_a=m["peak_a"] - r.peak_a,
                            delta_b=m["peak_b"] - r.peak_b,
                            delta_left=m["min_left"] - r.min_left,
                            energy=m["energy"],
                            delta_mwh=m["energy"] - r.energy,
                            notice=NOTE,
                        )
                    )
            print(name, dt, len(rows), flush=True)
    csv_out(root / "convergence.csv", rows)
    df = pd.DataFrame(rows)
    delta = []
    for (case, n), sub in df.groupby(["case", "n"]):
        error = sub[sub.dt == sub.dt.min()]
        dt_max = sub.dt.max()
        t0 = sub[sub.dt == dt_max]
        lower = sub.loc[~sub.passed, "dt"]
        passed = sub.groupby("dt").passed.all()
        smallest_failed = None if lower.empty else lower.min()
        largest_passed = None if not passed.any() else passed[passed].index.max()
        need(error[["delta_a", "delta_b", "delta_left"]].abs().max().max() < 0.01, "步长仍未收敛")
        delta.append(
            dict(
                case=case,
                n=n,
                nominal_dt=dt_max,
                nominal_peak=t0[["peak_a", "peak_b"]].max().max(),
                max_pass_dt=largest_passed,
                min_fail_dt=smallest_failed,
                fine_dt=error.dt.min(),
                fine_peak=error[["peak_a", "peak_b"]].max().max(),
                continuous_peak=error[["continuous_peak_a", "continuous_peak_b"]].max().max(),
                max_temp_diff=error[["delta_a", "delta_b"]].abs().max().max(),
                max_left_diff=error.delta_left.abs().max(),
                energy_difference=sub.delta_mwh.abs().max(),
            )
        )
    print(delta)
    write(
        root / "convergence.json",
        dict(
            results=delta,
            checks=len(rows),
            file=sha(root / "convergence.csv"),
            notice=NOTE,
            method="固定动作，9 或 7 档离散时间步长与连续目标试算对照。仅用于诊断离散化敏感性。",
        ),
    )


if __name__ == "__main__":
    main()
