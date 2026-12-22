"""Rebuild the full -60…+720 s trace without modifying a saved experiment."""
from __future__ import annotations

from dataclasses import fields
from pathlib import Path
import shutil
import re

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .common import OUT, key, write_json, csv_out, snapshot
from .afd import resolve
from .event_library import Library
from .transient import Trial, EventClock
from .event_audit import audit_run, integrate_power
from .events import EVENT, replay_frames, save_test, CAPTION
from .jobs import read, export
from .recovery import END, FOLDER, load_clock


def trial_setup(eid):
    """Refinement points are standalone extended runs. They have no 300 s parent."""
    if not re.fullmatch(r"(?:R-)?E[F]?-[A-Za-z0-9_-]+", eid):
        raise ValueError("延长事件编号格式不正确")
    name = "R-" + eid.removeprefix("R-")
    candidates = list(FOLDER.glob("*/" + name + "/summary.json"))
    if len(candidates) != 1:
        raise ValueError("找不到唯一延长事件 " + name)
    root = candidates[0].parent
    src = read(root / "summary.json")
    group = EVENT / root.parent.name
    meta = read(group / "library.json")
    if src["end_s"] != END or src["experiment"] != name or src["library_id"] != meta["library"]:
        raise ValueError(name + " 时窗、编号或控制库不匹配")
    timings = load_clock(root, src)
    if src["parent"]:
        first = group / src["parent"]
        prefix = read(first / "event.json")
        if prefix["initial_id"] != src["initial_id"] or prefix["plan_id"] != src["prefix_plan"]:
            raise ValueError(name + " 首段初态或镜单不符")
        timings.update(load_clock(first, prefix))
    return group, src, meta, timings


def replay_extended(eid):
    group, src, meta, timings = trial_setup(eid)
    s = snapshot()
    static = OUT / "static" / src["static_source"]
    sc = resolve(meta["scene"]["config"])
    permission = meta["mask_scope"]
    if isinstance(permission, list):
        permission = tuple(permission)
    lib = Library(s, sc, static, panel=src["panel"], permission=permission, cloud_panel=src["cloud_panel"])
    with np.load(group / "control_library.npz") as cat:
        if (lib.id != src["library_id"] or s.signature != src["input_id"]
                or not np.array_equal(cat["masks"], lib.masks) or not np.array_equal(cat["kks"], s.kks)):
            raise ValueError(eid + " 输入或控制库签名不符")
        lib.initial_temp = cat["initial_temp"]
        lib.initial_id = key(lib.initial_mask, lib.pose, lib.initial_temp, lib.initial_flow, s.vector, lib.tau)
    trial = Trial(**{f.name: src[f.name] for f in fields(Trial)})
    run = EventClock(lib, trial, src["experiment"], detail=True, latencies=timings).run()
    if run.active.identity != src["prefix_plan"] or run.movecount.sum() != src["prefix_actions"]:
        raise ValueError(eid + " 首段重放动作不符")
    run.extend(END)
    if any(d["cycle"] not in timings for d in run.decisions):
        raise ValueError(eid + " 缺决策时钟")
    result = audit_run(run)
    summary = result["summary"]
    frame = result["timeline"]
    prefix = frame[frame.time_s <= 240.]
    first_energy = integrate_power(prefix.time_s.to_numpy(), prefix.power_mw.to_numpy())
    diffs = {"prefix_mwh": abs(first_energy - src["matched_mwh"])}
    for k in ("energy_mwh", "over_s", "peak_kw", "peak_a_c", "peak_b_c", "raw_over_s", "actions"):
        diffs[k] = abs(summary[k] - src[k])
    stable = np.abs(result["salt"][-1, :, :, -1] -
                    result["salt"][np.searchsorted(frame.time_s.to_numpy(), END-60), :, :, -1]).max() <= .01
    if (max(diffs.values()) > 1e-8 or bool(summary["passed"] and stable) != src["passed"]
            or summary["plan_id"] != src["plan_id"] or summary["initial_id"] != src["initial_id"]):
        raise ArithmeticError(eid + " 延长回放超差 " + str(diffs))
    result["summary"] = src
    return result, dict(experiment=src["experiment"], passed=src["passed"], plan_id=src["plan_id"], **diffs)


def rebuild(eid):
    with threadpool_limits(limits=1):
        result, differences = replay_extended(eid)
        src, run = result["summary"], result["run"]
        lib = run.lib
        eid = src["experiment"]
        dest = OUT / "replays_extended" / eid
        dest.mkdir(exist_ok=True, parents=True)
        static = OUT / "static" / src["static_source"]
        shutil.copy2(static / "static.npz", dest / "static.npz")
        for name in ("mirrors.csv", "curve.csv", "grids.csv", "iterations.csv"):
            df = pd.read_csv(static / name, float_precision="round_trip")
            df["experiment"] = eid
            csv_out(dest / name, df)
        base = read(static / "summary.json")
        base.update(experiment=eid, mode="dynamic", panel=src["panel"], static_pass=base["feasible"],
                    event_mwh=src["energy_mwh"], feasible=src["passed"], reason=src["reason"],
                    event_status=src, window_s=src["window_s"])
        write_json(dest / "summary.json", base)
        cfgfile = read(static / "config.json")
        cfgfile.update(experiment=eid, mode="dynamic", panel=src["panel"], event=src,
                       source_experiment=static.name, initial_id=src["initial_id"], library=lib.id)
        write_json(dest / "config.json", cfgfile)
        save_test(result, dest, True)
        write_json(dest / "replay.json", dict(scenario_id=lib.sc.id, input_id=lib.s.signature, summary=src,
                   frames=replay_frames(result), batches=run.movements, decisions=run.decisions,
                   event_grids=result["grids"], masses=result["masses"], notice=CAPTION, extended=True))
        write_json(dest / "reproduction.json", differences)
        export(lib.s, dest, lib.sc)
        print(eid, src["reason"], src["peak_a_c"], src["peak_b_c"], src["energy_mwh"], flush=True)
        return differences


def adjacent(series):
    d = pd.read_csv(OUT / "recovery_summary.csv")
    group = d[d.series == series].sort_values("delay")
    ok = group[group.passed]
    if ok.empty:
        return []
    good = ok.iloc[-1]
    return [good.experiment, *group[group.delay > good.delay].experiment.head(1)]


def build():
    names = ["E-S3-P0-D3", "E-S3-P0-D4", "E-S1-P3-D3",
             *adjacent("E-S5-P3-mask-pm0p001"), *adjacent("E-S5-P3-r45-p0p001")]
    records = [rebuild(name) for name in names]
    csv_out(OUT / "validation" / "extended_replay_difference.csv", records)
    print("extended UI replays", len(records))
    return records


if __name__ == "__main__":
    build()
