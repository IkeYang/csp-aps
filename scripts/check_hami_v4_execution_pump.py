"""Separate thermal integration resolution, pump target update period and update clock phase.

A replay sensitivity experiment, not a measured controller. The issued actions, sun,
weather, thermal parameters and request-to-effect clock remain unchanged throughout.
The delayed sample-and-hold target is held until the next sample. The rate-limited
pump ramps between samples with an exact fractional-step mean at setpoint arrival.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from check_hami_v4_execution_grid import ROOT, SELECTED, reconstruct_packets, require

from cspaps.hami_v3.common import NOTE, csv_out, sha
from cspaps.hami_v4.execution import load_result, optical_timeline, prepare_scene
from cspaps.hami_v4.inventory import inventories, tail_check
from cspaps.hami_v4.physics import environment, pump_ramp, simulate
from cspaps.hami_v4.resources import ensure_capacity, limit
from cspaps.hami_v4.spec import OUT, read, write

DT = 1 / 128
PERIODS = [DT, 1 / 16, 1 / 4, 1 / 2, 1, 2, 5, 15]


def held_target(reference, cfg, start, period, offset):
    """Sample before transport lag. No forward-looking pump demand."""
    count = int(round(period / DT))
    phase = int(round(offset / DT))
    lag = int(round(cfg["pump_delay"] / DT))
    require(period == DT * count and offset == phase * DT and 0 <= phase < count, "刷新周期与积分步长不符")
    i = np.arange(len(reference.t))
    sample = ((i - lag - phase) // count) * count + phase
    require(np.all(sample <= i - lag), "泵目标不能使用未来值")
    target = np.where((sample >= 0)[:, None], reference.demand[sample.clip(0)], start)
    flow, mean = pump_ramp(start, target, DT, cfg["up"], cfg["down"])
    return replace(reference, delayed=target, flow=flow, midflow=mean)


def fine_view(parent, step=DT):
    params = dict(parent.cfg, dt=step)
    return SimpleNamespace(**{**vars(parent), "cfg": params, "sky": replace(parent.sky, cfg=params)})


def environments(parent):
    envs = {}
    checks = []
    cfg = parent.cfg
    ref = environment(fine_view(parent), cfg["tail"])
    for period in PERIODS:
        phases = [0] if period == DT else [0, period / 4, period / 2, 3 * period / 4]
        for offset in phases:
            if period == DT:
                e = ref
            else:
                e = held_target(ref, cfg, parent.plan.flows, period, offset)
            if offset == 0 and period <= cfg["dt"]:
                c = environment(fine_view(parent, period), cfg["tail"])
                stride = round(period / DT)
                d = np.max(np.abs(c.delayed - e.delayed[::stride]))
                df = np.max(np.abs(c.flow - e.flow[::stride]))
                mean = e.midflow[:-1].reshape(-1, stride, 2).mean(axis=1)
                dm = np.max(np.abs(c.midflow[:-1] - mean))
                require(max(d, df, dm) < 1e-7, "泵流量或平均值与粗网格不一致")
                checks.append(
                    dict(period_s=period, phase_s=offset, demand_error=d, flow_error=df, mean_error=dm)
                )
            envs[period, offset] = e
    return envs, checks


def scan(name):
    index = read(ROOT / name / "checked.json")
    scene, parent = prepare_scene(index["run"], notify=print)
    dest = ROOT / "pump" / name
    dest.mkdir(parents=True, exist_ok=True)
    require(index["scene"] == scene.signature, "工况不一致")
    cfg = parent.cfg
    require(
        cfg["initial"] == "steady"
        and cfg["pump"] == "slow"
        and cfg["pump_delay"] == 9
        and cfg["up"] == 0.55
        and cfg["down"] == 2.2,
        "研究参数改变",
    )
    envs, checks = environments(parent)
    rows, summary, stats = [], [], {}
    for tag in ["w14500", *SELECTED[name]]:
        trial = load_result(index["run"], scene.signature, index["trials"][tag])
        _, switches = reconstruct_packets(scene, trial, True)
        bank, events = optical_timeline(parent, switches, lambda _: None)
        view = fine_view(bank)
        stat = trial["branches"]["aps"]
        require(not stat["pending"], "本试验只统计完整动作")
        for (period, offset), obs in envs.items():
            batch = []
            for model in inventories(view):
                kg = model.cfg["inventory"]
                sim = simulate(model, obs, 0, cfg["tail"], 0, bank.plan.temp, events, details=False)
                m = sim.summary
                require(
                    np.isfinite(sim.values[:, 0]).all() and np.isfinite(sim.temp).all(),
                    "存在无效光学或热状态",
                )
                truncated, _ = tail_check(model, sim, False)
                require(abs(m["energy"] - stat["heat"]) < 1e-7, "固定时钟改变热量")
                k = sim.temp[:, :, -1].max(axis=1).argmax()
                row = dict(
                    name=name,
                    case=tag,
                    run=trial["run"],
                    trial=trial["trial"],
                    kg=kg,
                    integration_s=DT,
                    period_s=period,
                    phase_s=offset,
                    required=cfg["guard_inventory"] or kg == cfg["inventory"],
                    peak=max(m["peak_a"], m["peak_b"]),
                    peak_s=sim.t[k],
                    peak_a=m["peak_a"],
                    peak_b=m["peak_b"],
                    min_left=m["min_left"],
                    energy=m["energy"],
                    truncated=truncated,
                    valid=m["valid"],
                    physical_complete=m["passed"] and not truncated,
                    execution_ok=stat["execution_ok"],
                    passed=bool(m["passed"] and not truncated and stat["execution_ok"]),
                    notice=NOTE,
                )
                rows.append(row)
                if row["required"]:
                    batch.append(row)
                del sim
            worst = max(batch, key=lambda r: r["peak"])
            summary.append(
                dict(
                    name=name,
                    case=tag,
                    run=trial["run"],
                    trial=trial["trial"],
                    integration_s=DT,
                    period_s=period,
                    phase_s=offset,
                    peak=worst["peak"],
                    peak_s=worst["peak_s"],
                    kg=worst["kg"],
                    min_left=min(r["min_left"] for r in batch),
                    physical_complete=all(r["physical_complete"] for r in batch),
                    all_required=all(r["passed"] for r in batch),
                    notice=NOTE,
                )
            )
        base = max(
            max(s["peak_a"], s["peak_b"])
            for s in trial["samples"]
            if s["branch"] == "aps" and s["primary"] and s["dt"] == cfg["dt"]
        )
        test = [r for r in summary if r["case"] == tag]
        equal = next(r["peak"] for r in test if r["period_s"] == cfg["dt"] and not r["phase_s"])
        fine = next(r["peak"] for r in test if r["period_s"] == DT)
        stats[tag] = dict(
            original=base,
            fixed_update=equal,
            fast_update=fine,
            delta_integration=equal - base,
            delta_refresh=fine - equal,
            periods={
                str(p): dict(
                    cold=min(r["peak"] for r in test if r["period_s"] == p),
                    hot=max(r["peak"] for r in test if r["period_s"] == p),
                    passed=sum(r["all_required"] for r in test if r["period_s"] == p),
                )
                for p in PERIODS
            },
        )
        print(name, tag, base, equal, fine, stats[tag]["periods"]["1"], flush=True)
        csv_out(dest / "samples.csv", rows)
        csv_out(dest / "summary.csv", summary)
        del bank, view, model
    csv_out(dest / "flow.csv", checks)
    result = dict(
        name=name,
        run=scene.data["id"],
        signature=scene.signature,
        cases=stats,
        integration_s=DT,
        original_period_s=cfg["dt"],
        samples=len(rows),
        groups=len(summary),
        max_flow_error=max(max(c[k] for k in ("demand_error", "flow_error", "mean_error")) for c in checks),
        files={p.name: sha(p) for p in dest.glob("*.csv")},
        notice=NOTE,
    )
    write(dest / "checked.json", result)
    print(name, "OK", result["samples"], result["max_flow_error"])


def main():
    limit()
    ensure_capacity(OUT, 6)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", default=list(SELECTED))
    args = parser.parse_args()
    for name in args.names:
        scan(name)


if __name__ == "__main__":
    main()
