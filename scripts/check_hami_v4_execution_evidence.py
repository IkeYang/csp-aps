"""Bind independently checked pump sensitivity tables to the matching immutable execution trials."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from check_hami_v4_execution_grid import ROOT, SELECTED, require

from cspaps.hami_v3.common import NOTE, csv_out, sha
from cspaps.hami_v4.execution import load_result
from cspaps.hami_v4.spec import OUT, clean, digest, read, write


def main():
    summary = {}
    totals = []
    for name in SELECTED:
        scope = read(ROOT / name / "checked.json")
        run = scope["run"]
        sig = scope["scene"]
        grid = read(ROOT / "grid" / name / "checked.json")
        pump = read(ROOT / "pump" / name / "checked.json")
        files = {}
        for group, source in (("grid", grid), ("pump", pump)):
            require(source["signature"] == sig and source["run"] == run, "附表与归档不一致")
            for csv, h in source["files"].items():
                file = ROOT / group / name / csv
                require(h == sha(file), "详细样本已变化")
                files[file.relative_to(ROOT).as_posix()] = h
        file = ROOT / name / "results.csv"
        require(scope["sha"] == sha(file), "汇总表已变化")
        files[file.relative_to(ROOT).as_posix()] = scope["sha"]
        results = pd.read_csv(file)
        rows = pd.read_csv(ROOT / "pump" / name / "summary.csv")
        all_samples = pd.read_csv(ROOT / "pump" / name / "samples.csv")
        details = pd.read_csv(ROOT / "grid" / name / "direct.csv")
        items = {}
        for tag, data in pump["cases"].items():
            trial = scope["trials"][tag]
            v = load_result(run, sig, trial)
            require(v["seal"] == results[results["case"] == tag].seal.unique().item(), "动作摘要不一致")
            selection = rows[rows.trial == trial].sort_values(["period_s", "phase_s"])
            require(len(selection) == 29 and selection["case"].eq(tag).all(), "泵时钟缺项")
            points = []
            for row in selection.itertuples():
                q = all_samples[
                    (all_samples.trial == trial)
                    & (all_samples.period_s == row.period_s)
                    & (all_samples.phase_s == row.phase_s)
                ]
                active = q[q.required]
                require(len(q) == 5 and len(active) == (5 if v["guard"] else 1), "库存缺项")
                require(
                    active.passed.all() == row.all_required
                    and active.physical_complete.all() == row.physical_complete
                    and np.isclose(active.peak.max(), row.peak, rtol=0, atol=1e-8)
                    and np.isclose(active.min_left.min(), row.min_left, rtol=0, atol=1e-8),
                    "附表与库存判定不符",
                )
                points.append(
                    {
                        k: getattr(row, k)
                        for k in (
                            "period_s",
                            "phase_s",
                            "peak",
                            "kg",
                            "peak_s",
                            "min_left",
                            "physical_complete",
                            "all_required",
                        )
                    }
                )
            t = grid["cases"].get(tag)
            if t:
                require(t["archived"] == v["branches"]["aps"]["passed"], "固定镜单归档已变化")
                require(
                    abs(data["fast_update"] - t["peak_by_dt"]["0.0078125"]) < 1e-7, "泵刷新对照与最细步长不符"
                )
            direct = details[details.trial == trial]
            items[trial] = dict(
                reference=v["seal"],
                name=name,
                case=tag,
                integration_s=pump["integration_s"],
                clock=pump["original_period_s"],
                grid=t,
                direct=len(direct),
                max_error=direct.max_error.max() if len(direct) else None,
                original=data["original"],
                fixed_update=data["fixed_update"],
                fast_update=data["fast_update"],
                delta_integration=data["delta_integration"],
                delta_refresh=data["delta_refresh"],
                points=points,
            )
            totals.append(
                dict(
                    name=name,
                    case=tag,
                    run=run,
                    trial=trial,
                    archived=v["branches"]["aps"]["passed"],
                    guard=v["guard"],
                    original=data["original"],
                    fixed_update=data["fixed_update"],
                    fast_update=data["fast_update"],
                    delta_integration=data["delta_integration"],
                    delta_refresh=data["delta_refresh"],
                    direct=len(direct),
                    tested=len(points),
                    phase_passes=sum(r["all_required"] for r in points),
                    notice=NOTE,
                )
            )
        dest = OUT / "execution" / run / "sensitivity.json"
        payload = clean(dict(scene_sha=sig, run=run, trials=items, files=files, notice=NOTE))
        write(dest.with_suffix(".tmp"), dict(payload, seal=digest(payload)))
        os.replace(dest.with_suffix(".tmp"), dest)
        summary[name] = dict(
            run=run,
            scene_sha=sig,
            trials=scope["trials"],
            sealed=sha(dest),
            samples=scope["samples"],
            max_error=scope["max_error"],
            pump_samples=pump["samples"],
            pump_groups=pump["groups"],
            max_flow_error=pump["max_flow_error"],
            grid_samples=grid["samples"],
            **{k: grid[k] for k in ("direct", "cells", "completed", "packets", "counts", "max_mw")},
            max_kw_m2=grid["max_error"],
        )
    csv_out(ROOT / "summary.csv", totals)
    write(ROOT / "checked.json", dict(cases=summary, sha=sha(ROOT / "summary.csv"), notice=NOTE))
    print("verified", len(totals), "sensitivity studies")
    for k in (
        "samples",
        "packets",
        "completed",
        "direct",
        "cells",
        "grid_samples",
        "pump_samples",
        "pump_groups",
    ):
        print(k, sum(x[k] for x in summary.values()))


if __name__ == "__main__":
    main()
