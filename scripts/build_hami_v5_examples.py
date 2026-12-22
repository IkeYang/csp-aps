#!/usr/bin/env python3
"""Recompute the V5 comparison library in a separate, bounded V4 output directory."""
from __future__ import annotations

import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
for option in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
               "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[option] = "1"
os.environ["HAMI_V4_WORKERS"] = "3"


def early_event(identifier):
    """Rebuild the six-second experiment from the archived V4 sensitivity study."""
    from cspaps.hami_v4.archive import folder_for, pack, publish, tables
    from cspaps.hami_v4.dispatch import analyze
    from cspaps.hami_v4.field import prepare
    from cspaps.hami_v4.inventory import replay, tail_check
    from cspaps.hami_v4.physics import simulate
    from cspaps.hami_v4.plans import solve_plan
    from cspaps.hami_v4.spec import normalize, read, write
    from cspaps.hami_v5 import examples

    tic = time.perf_counter()
    ref = read(examples.STUDY / "config.json")
    base, sc = normalize(ref["cfg"])
    plan = solve_plan(base, sc)
    cfg = examples.configuration(identifier)
    bank = prepare(plan, cfg)
    if (plan.code != ref["plan"] or sc.id != ref["scenario_id"] or
            [dict(label=c.label, plan=c.plan) for c in bank.actions] != ref["control"]):
        raise ValueError("云早散六秒的镜单与原始灵敏度试验不符")
    records, obs = analyze(bank)
    commands = ref["frozen"]
    events = [(cmd["effective"], cmd["action"]) for cmd in commands]
    sim = simulate(bank, obs, 0, cfg["tail"], 0, plan.temp, events)
    review = replay(bank, obs, plan.temp, events, False, sim)
    truncated, movement = tail_check(bank, sim, False)
    changes = {k: sum(c[k] for c in commands) for k in ("added", "removed", "aimed")}
    verified = sim.summary["passed"] and not truncated
    changed = set()
    for command in commands:
        old, new = (bank.actions[command[k]] for k in ("before", "action"))
        changed.update(((old.on != new.on) | (old.on & new.on & (old.pose != new.pose).any(axis=1))).nonzero()[0])
    sim.summary.update(title="沿用原动作时序", mode="fixed", truncated=bool(truncated), tail_change_c=movement,
                       nominal_passed=verified, passed=verified, inventory_passed=all(r["passed"] for r in review),
                       changed=len(changed), commands=len(commands), total_actions=sum(changes.values()), **changes)
    records["fixed"] = dict(trace=sim, summary=sim.summary, commands=commands, decisions=[], trials=[], inventory=review)
    examples.check_early_study({k:v["summary"] for k,v in records.items()})
    folder = folder_for(identifier)
    folder.mkdir(exist_ok=False, parents=True)
    name = "V5/" + identifier
    write(folder / "input.json", dict(id=identifier, cfg=cfg, case=name, scenario=sc.info, study=ref["experiment"]))
    model = pack(identifier, bank, records, obs)
    model["case"] = name
    tables(folder, model, bank, records)
    publish(folder, model, tic)


def build():
    folder = ROOT / "results/hami_v5/prebuilt/examples"
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".build-", dir=folder) as tmp:
        os.environ["HAMI_V4_OUT"] = tmp
        from cspaps.hami_v4.archive import run
        from cspaps.hami_v4.exchange import load_scene
        from cspaps.hami_v4.resources import ensure_capacity, limit
        from cspaps.hami_v4.spec import OUT, write
        from cspaps.hami_v5 import examples
        limit()
        if OUT != Path(tmp):
            raise ValueError("模拟工况需要独立计算目录")
        (folder / "runs").mkdir(exist_ok=True)
        for identifier in examples.IDS:
            dest = examples.path(identifier)
            if not dest.exists():
                ensure_capacity(folder, 1.)
                run(examples.configuration(identifier), identifier=identifier, name="V5/" + identifier)
                (OUT / "runs" / identifier).rename(dest)
            row = examples.item(identifier)
            load_scene(dest, identifier, row["sha"])
            print(identifier, row["title"], row["passed"], row["actions"], row["gain"], flush=True)
        write(folder / "summary.json", examples.catalog())
        destination = examples.path(examples.EARLY)
        if not destination.exists():
            ensure_capacity(folder, 1.)
            early_event(examples.EARLY)
            (OUT / "runs" / examples.EARLY).rename(destination)
        manifest = examples.manifest(examples.EARLY)
        load_scene(destination, examples.EARLY, manifest["files"]["scene.json"])
        print(examples.EARLY, {k:(s["peak_a"],s["peak_a_s"]) for k,s in manifest["summary"].items()})


if __name__ == "__main__":
    build()
