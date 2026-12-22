"""One-factor-at-a-time studies around the B cloud event, including frozen-control replay."""

from __future__ import annotations

import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from ..hami_v3.common import MASS, csv_out
from .archive import new_id
from .dispatch import analyze
from .field import prepare
from .physics import simulate
from .plans import solve_plan
from .resources import ensure_capacity
from .spec import NOTE, OUT, digest, normalize, source_hash, write


def variant(bank, **changes):
    """Reuse only optics. The weather trajectory and pump time series are recomputed."""
    if set(changes) - {"dt", "inventory", "early", "lookahead", "delay", "pump", "up", "down", "pump_delay"}:
        raise ValueError("光学相关参数改变后请重建候选库")
    cfg, sc = normalize({**bank.cfg, **changes})
    if sc.id != bank.sc.id:
        raise ValueError("限值版本已变化")
    return SimpleNamespace(**{**vars(bank), "cfg": cfg, "sky": replace(bank.sky, cfg=cfg)})


def measured(summary):
    return {
        k: summary.get(k)
        for k in (
            "valid",
            "passed",
            "truncated",
            "energy",
            "min_online",
            "mean_online",
            "changed",
            "total_actions",
            "peak_a",
            "peak_b",
            "temperature_s",
            "optical_s",
            "max_afd",
            "min_left",
            "first",
            "first_constraint",
            "gain_mwh",
            "tail_change_c",
        )
    }


def controls(bank, commands):
    return "|".join(
        f"{e['request']}+{e['effective'] - e['request']}:{bank.labels[e['action']]}" for e in commands
    )


def perform(folder=None):
    """Archive each completed sample so an interrupted experiment is still diagnosable."""
    start = time.perf_counter()
    cfg, sc = normalize({})
    dest = folder or OUT / "sensitivity" / new_id("SENS")
    dest.mkdir(parents=True, exist_ok=False)
    ensure_capacity(dest, 6)
    plan = solve_plan(cfg, sc)
    bank = prepare(plan, cfg)
    baseline, _ = analyze(bank)
    schedule = baseline["aps"]["commands"]
    fixed = [(e["effective"], e["action"]) for e in schedule]
    identity = dict(experiment=dest.name, plan=plan.code, scenario_id=sc.id, notice=NOTE)
    write(
        dest / "config.json",
        {
            **identity,
            "cfg": cfg,
            "source": source_hash(),
            "frozen": schedule,
            "control": [dict(label=c.label, plan=c.plan) for c in bank.actions],
            "note": "frozen 为同一批整镜相同生效时刻重放，closed 为各自重算，数据全部采用真实天气时钟验算",
        },
    )
    print(dest, flush=True)
    records = []

    def store(group, b, mode, summary, actions, **other):
        row = dict(
            **identity,
            study=group,
            mode=mode,
            **measured(summary),
            cfg_id=digest(b.cfg),
            commands=actions,
            **other,
        )
        for k in (
            "inventory",
            "dt",
            "delay",
            "reserve",
            "early",
            "lookahead",
            "pump",
            "pump_delay",
            "up",
            "down",
        ):
            row[k] = b.cfg[k]
        records.append(row)
        csv_out(dest / "results.csv", records)

    def evaluate(group, **opts):
        b = variant(bank, **opts)
        results, obs = analyze(b)
        for name, result in results.items():
            store(group, b, name, result["summary"], controls(b, result["commands"]))
        if group in ("inventory", "step", "edge", "ramp"):
            replay = simulate(b, obs, 0, cfg["tail"], 0, plan.temp, fixed)
            stat = replay.summary
            movement = np.max(
                np.abs(
                    replay.temp[-1, :, -1] - replay.temp[np.searchsorted(replay.t, cfg["tail"] - 30), :, -1]
                )
            )
            stat["truncated"] = bool(
                movement > 0.1
                or np.any(np.abs(replay.flow[-1] - plan.flows) > 0.1)
                or not np.allclose(b.sky.at(replay.phase[-1]), 1.0)
            )
            stat.update(
                tail_change_c=movement,
                passed=stat["passed"] and not stat["truncated"],
                changed=baseline["aps"]["summary"]["changed"],
                total_actions=baseline["aps"]["summary"]["total_actions"],
            )
            store(group, b, "frozen", stat, controls(bank, schedule))
        a = results["aps"]["summary"]
        print(
            group,
            opts,
            "APS",
            a["passed"],
            a["min_left"],
            a["peak_a"],
            controls(b, results["aps"]["commands"]),
            flush=True,
        )

    for dt in (1.0, 0.5, 0.25):
        evaluate("step", dt=dt)
    for mass in MASS:
        evaluate("inventory", inventory=float(mass), dt=0.25)
    for early in (0, 6, 12, 18, 24):
        for lookahead in sorted({0, early}):
            evaluate("edge", early=early, lookahead=lookahead)
    for up in (0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.85, 1.0):
        evaluate("ramp", pump="custom", pump_delay=9, up=up, down=2.2)
    for delay in (1, 4, 8, 12, 15, 20, 30, 45, 60, 75, 90, 100, 105, 110, 111, 112, 115, 145):
        evaluate("delay", delay=delay)
    for reserve in (
        0.0,
        0.02,
        0.04,
        0.05,
        0.06,
        0.08,
        0.10,
        0.12,
        0.15,
        0.20,
        0.30,
        0.40,
        0.50,
        0.60,
        0.75,
        1.0,
    ):
        local, _ = normalize(dict(reserve=reserve))
        b = bank if reserve == cfg["reserve"] else prepare(plan, local)
        records_by_mode, _ = analyze(b)
        if (
            controls(b, records_by_mode["aps"]["commands"]) != controls(bank, schedule)
            or abs(records_by_mode["aps"]["summary"]["energy"] - baseline["aps"]["summary"]["energy"]) > 1e-10
        ):
            raise ArithmeticError("对照比例污染了 APS 方案")
        for name, result in records_by_mode.items():
            store("reserve", b, name, result["summary"], controls(b, result["commands"]))
        c = records_by_mode["conservative"]["summary"]
        print(
            "reserve",
            reserve,
            c["passed"],
            c["peak_a"],
            records_by_mode["aps"]["summary"]["gain_mwh"],
            flush=True,
        )
    write(
        dest / "completed.json",
        dict(
            **identity,
            count=len(records),
            elapsed=time.perf_counter() - start,
            rows_sha256=digest([{k: repr(v) for k, v in row.items()} for row in records]),
        ),
    )
    return dest


if __name__ == "__main__":
    from .resources import limit

    limit()
    perform()
