"""Compare a clean V3 run against the original archive, preserving both wall clocks."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from cspaps.hami_v3 import verify_archive as checker
from cspaps.hami_v3.common import NOTE, csv_out, sha
from cspaps.hami_v4.resources import limit
from cspaps.hami_v4.spec import OUT, clean, write

BASE = OUT / "validation" / "legacy"
FIXED = ("height_grids.csv", "same_height.csv", "small_mip.csv", "moving_perturbations.csv")
IDENTITY = (
    "scenario",
    "scenario_id",
    "source",
    "input_id",
    "initial_id",
    "mask_id",
    "plan_id",
    "initial_mask_id",
    "library_id",
    "strategy",
    "seed",
    "profile",
    "beta",
    "modifier",
    "scope",
    "margin",
    "solver_reserve",
    "method",
    "comparison_type",
    "panel",
    "mask_permission",
    "aim_permission",
    "phase",
    "delay",
    "ramp",
    "reserve",
    "pump",
    "actions",
    "passed",
    "feasible",
    "reason",
    "first_failure",
    "online",
    "off",
    "added",
    "removed",
    "power_mw",
)
MEASURES = (
    "energy_mwh",
    "peak_a_c",
    "peak_b_c",
    "first_effective_s",
    "peak_kw",
    "min_left",
    "over_s",
    "raw_over_s",
    "over_temp_s",
    "invalid_s",
)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def table(file):
    frame = pd.read_csv(file, low_memory=False).set_index("experiment").sort_index()
    require(frame.index.is_unique, "试验编号重复")
    return frame


def summarize(fresh):
    left = checker.OUT
    require(left != fresh, "原归档与复算路径必须不同")
    fixed = {}
    for file in FIXED:
        sig = sha(left / file)
        require(sig == sha(fresh / file), file + " 与原档不同")
        fixed[file] = dict(rows=len(pd.read_csv(fresh / file)), sha=sig)
    details = pd.read_csv(BASE / "repeat_static.csv")
    require(len(details) == 153 and details.identical.all(), "静态记录不一致")
    name = "afd_comparison.csv"
    a, b = table(left / name), table(fresh / name)
    require(a.index.equals(b.index) and len(a) == 3498, "试验编号有重复或缺项")
    paired = b[["mode", "scenario_id", "initial_id", "mask_id", "plan_id", "feasible", "reason"]].copy()
    identities = {}
    for col in IDENTITY:
        eq = (a[col] == b[col]).fillna(False) | (a[col].isna() & b[col].isna())
        identities[col] = int(eq.sum())
        paired["same_" + col] = eq
    paired["agree"] = paired[["same_" + col for col in IDENTITY]].all(axis=1)
    diffs = {}
    for k in MEASURES:
        require(a[k].isna().equals(b[k].isna()), k + " 缺项")
        d = b[k] - a[k]
        paired["original_" + k] = a[k]
        paired["recomputed_" + k] = b[k]
        paired["diff_" + k] = d
        idx = d.abs().idxmax()
        diffs[k] = dict(
            experiment=idx,
            max_abs=float(d.abs().max()),
            abs_gt_1e_9=int((d.abs() > 1.0e-9).sum()),
            original=a.at[idx, k],
            recomputed=b.at[idx, k],
        )
    clock = []
    for label, filename in [
        ("original", BASE / "clock_verification.csv"),
        ("recomputed", fresh / "validation" / "clock_verification.csv"),
    ]:
        frame = table(filename)
        require(
            frame.index.equals(b.index[b["mode"].str.startswith("dynamic")])
            and frame.matches.all()
            and not frame.mask_changed.any(),
            label + " 回放与实算有差异",
        )
        clock.append(
            dict(
                clock=label,
                checked=len(frame),
                matched=int(frame.matches.sum()),
                known_over_while_invalid=int(frame.known_over_while_invalid.sum()),
                error=float(frame.filter(regex="_error$").max().max()),
                sha=sha(filename),
            )
        )
        paired[label + "_replay_verified"] = frame.matches
        paired[label + "_solve_s"] = frame.solve_s
        paired[label + "_verify_s"] = frame.verify_s
    paired["notice"] = NOTE
    csv_out(BASE / "paired.csv", paired.reset_index())
    require(paired.agree.all(), "对照存在差异，见 paired.csv")
    groups = {k: dict(records=len(x), feasible=int(x.feasible.sum())) for k, x in b.groupby("mode")}
    aux = {}
    for label in ["replay_difference", "extended_replay_difference", "baseline_identity", "solver_states"]:
        f = fresh / "validation" / (label + ".csv")
        if f.is_file():
            aux[label] = dict(rows=len(pd.read_csv(f)), sha=sha(f))
    digest = clean(
        dict(
            notice=NOTE,
            records=len(b),
            fixed=fixed,
            static=len(details),
            experiments=groups,
            differences=diffs,
            agreements=identities,
            clocks=clock,
            auxiliary=aux,
            original=sha(left / name),
            recomputed=sha(fresh / name),
            files={p.name: sha(p) for p in BASE.glob("*.csv")},
        )
    )
    write(BASE / "checked.json", digest)
    print(groups, clock, diffs, aux)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", type=Path, default=OUT / "repeated" / "v3")
    parser.add_argument(
        "--summarize", action="store_true", help="read completed repeat_static and both clock verifications"
    )
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    limit()
    BASE.mkdir(parents=True, exist_ok=True)
    if not args.summarize:
        checker.V = BASE
        checker.compare_static(args.fresh)
        checker.verify_all(args.workers)
    summarize(args.fresh)


if __name__ == "__main__":
    main()
