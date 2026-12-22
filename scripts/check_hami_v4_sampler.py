"""Replay P-series with pump target updates independent from heat integration.
Pair every adaptive result with the frozen G mirror list under identical observations.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from cspaps.hami_v3.common import NOTE, csv_out, sha
from cspaps.hami_v4.archive import folder_for, run
from cspaps.hami_v4.exchange import load_scene
from cspaps.hami_v4.inventory import inventories, tail_check
from cspaps.hami_v4.physics import environment, simulate
from cspaps.hami_v4.refine import TRACKS, check, reconstruct, reviewed
from cspaps.hami_v4.resources import ensure_capacity, limit
from cspaps.hami_v4.spec import OUT, case, normalize, read, write

DEST = OUT / "validation" / "sampler"
NAMES = ("P-025", "P-1", "P-2", "P-5", "P-15")
STEPS = (0.25, 0.125, 0.0625, 1 / 128)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def generate(fresh):
    file = OUT / "sampler.json"
    runs = {} if fresh or not file.exists() else read(file)
    for name in NAMES:
        if name not in runs:
            m = run(case(name), lambda _: None, name=name)
            print(name, m["id"], flush=True)
            check(m["id"], lambda _: None)
            runs[name] = m["id"]
            write(file, runs)
    return runs


def replay(name, scene, cfg, bank, ids, mode, source, trail):
    cmds = scene.data["branches"][mode]["commands"]
    events = [(c["effective"], ids.index(c["action"])) for c in cmds]
    pending = any(t > cfg["tail"] for t, _ in events)
    samples = []
    flow = None
    for dt in STEPS:
        params = dict(cfg, dt=dt)
        view = SimpleNamespace(**{**vars(bank), "cfg": params, "sky": replace(bank.sky, cfg=params)})
        obs = environment(view, cfg["tail"])
        factor = round(cfg["dt"] / dt)
        if flow is None:
            flow = obs.flow
            demand = obs.demand
        df = abs(flow - obs.flow[::factor]).max()
        require(
            df < 1e-7 and np.allclose(demand, obs.demand[::factor], atol=1e-9, rtol=0),
            "泵目标或流量受积分步长影响",
        )
        for model in inventories(view):
            sim = simulate(model, obs, 0, cfg["tail"], 0, bank.plan.temp, events, details=False)
            m = sim.summary
            require(
                abs(m["energy"] - scene.data["branches"][mode]["summary"]["energy"]) < 1e-7,
                "同镜单光热量不一致",
            )
            complete, _ = tail_check(model, sim, pending)
            r = dict(
                name=name,
                period=cfg["pump_period"],
                phase=cfg["pump_phase"],
                source=source,
                run=scene.data["id"],
                branch=mode,
                kg=model.cfg["inventory"],
                dt=dt,
                passed=bool(m["passed"] and not complete),
                truncated=complete,
                valid=m["valid"],
                min_left=m["min_left"],
                energy=m["energy"],
                peak_a=m["peak_a"],
                peak_b=m["peak_b"],
                peak=max(m["peak_a"], m["peak_b"]),
                flow_error=df,
                notice=NOTE,
            )
            samples.append(r)
            trail.append(r)
            del sim
    return dict(
        passed=all(r["passed"] for r in samples),
        peak=max(r["peak"] for r in samples),
        fine_peak=max(r["peak"] for r in samples if r["dt"] == STEPS[-1]),
        min_left=min(r["min_left"] for r in samples),
        energy=samples[0]["energy"],
        max_flow_error=max(r["flow_error"] for r in samples),
    )


def examine(runs):
    ref = read(OUT / "showcase.json")["G"]
    original = load_scene(folder_for(ref), ref)
    old, oi = reconstruct(original, lambda _: None)
    base = original.data["cfg"]
    rows, trail = [], []
    for name in NAMES:
        run_id = runs[name]
        scene = load_scene(folder_for(run_id), run_id)
        cfg = scene.data["cfg"]
        require(
            cfg == normalize(case(name))[0] == dict(base, pump_period=cfg["pump_period"], pump_phase=0.0),
            "工况变化不止目标刷新",
        )
        require(
            scene.data["static"]["plan_id"] == original.data["static"]["plan_id"]
            and np.array_equal(scene.unit, original.unit)
            and np.array_equal(scene.knots, original.knots),
            "起点或气象变化",
        )
        bank, ids = reconstruct(scene, lambda _: None)
        review = reviewed(read(folder_for(run_id) / "manifest.json"))
        fixed = replay(name, original, cfg, old, oi, "aps", "frozen_G", trail)
        actual = {k: replay(name, scene, cfg, bank, ids, k, "retuned", trail) for k in TRACKS}
        for v in review["records"]:
            t = next(
                r
                for r in reversed(trail)
                if r["name"] == name
                and r["source"] == "retuned"
                and (r["branch"], r["kg"], r["dt"]) == (v["branch"], v["kg"], v["dt"])
            )
            require(
                t["passed"] == v["passed"]
                and max(abs(t[k] - v[k]) for k in ("peak_a", "peak_b", "min_left", "energy")) < 1e-7,
                "正式复核不一致",
            )
        m = scene.data["branches"]["aps"]
        if name == "P-025":
            require(
                m["commands"] == original.data["branches"]["aps"]["commands"]
                and m["frames"] == original.data["branches"]["aps"]["frames"],
                "显式原周期改变了场景",
            )
        stat = actual["aps"]
        comparable = actual["conservative"]["passed"] and stat["passed"]
        rows.append(
            dict(
                name=name,
                run=run_id,
                reference=ref,
                signature=scene.signature,
                review=review["seal"],
                pump_period=cfg["pump_period"],
                pump_phase=cfg["pump_phase"],
                fixed_pass=fixed["passed"],
                fixed_peak=fixed["peak"],
                fixed_fine_peak=fixed["fine_peak"],
                fixed_min_left=fixed["min_left"],
                **stat,
                conservative=actual["conservative"]["passed"],
                hold=actual["hold"]["passed"],
                gain=stat["energy"] - actual["conservative"]["energy"] if comparable else None,
                moves=m["summary"]["total_actions"],
                min_online=m["summary"]["min_online"],
                requests="|".join(str(x["request"]) for x in m["commands"]),
                effects="|".join(str(x["effective"]) for x in m["commands"]),
                notice=NOTE,
            )
        )
        print(name, rows[-1], flush=True)
        csv_out(DEST / "results.csv", rows)
        csv_out(DEST / "samples.csv", trail)
        del scene, bank
    result = dict(
        baseline=ref,
        ids=runs,
        samples=len(trail),
        dt=STEPS,
        rows=rows,
        files={p.name: sha(p) for p in DEST.glob("*.csv")},
        notice=NOTE,
    )
    write(DEST / "checked.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    limit()
    DEST.mkdir(exist_ok=True, parents=True)
    ensure_capacity(OUT, 6)
    examine(generate(args.fresh))


if __name__ == "__main__":
    main()
