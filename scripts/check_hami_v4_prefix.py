"""Exhaust the fixed withdrawal order at two *given* action times.

An offline diagnostic. It does not give the minimum over other KKS orders,
pointing choices or execution schedules. No implicit modification of a published case.
"""

from __future__ import annotations

import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from cspaps.hami_v3.common import NOTE, csv_out, sha
from cspaps.hami_v4.exchange import load_scene
from cspaps.hami_v4.field import Control, candidates, prepare
from cspaps.hami_v4.inventory import inventories, tail_check
from cspaps.hami_v4.physics import environment, simulate
from cspaps.hami_v4.plans import solve_plan
from cspaps.hami_v4.refine import STEPS
from cspaps.hami_v4.resources import ensure_capacity, limit
from cspaps.hami_v4.spec import OUT, normalize, read, write


def require(test, name):
    if not test:
        raise ValueError(name)


def execute():
    limit()
    root = OUT / "validation" / "prefix"
    root.mkdir(exist_ok=True, parents=True)
    ensure_capacity(root, 4)
    at = time.perf_counter()
    keys = read(OUT / "showcase.json")
    scenes = {k: load_scene(OUT / "runs" / keys[k], keys[k]) for k in ("B", "G")}
    times = {}
    for k, s in scenes.items():
        actions = s.data["branches"]["aps"]["commands"]
        require(
            len(actions) == 2 and actions[0]["removed"] == actions[1]["added"] and actions[1]["action"] == 0,
            "两次端点切换",
        )
        times[k] = tuple(c["effective"] for c in actions)
    cfg, sc = normalize(scenes["B"].data["cfg"])
    plan = solve_plan(cfg, sc)
    require(
        plan.code == scenes["G"].data["static"]["plan_id"] == scenes["B"].data["static"]["plan_id"], "同初态"
    )
    require(
        cfg["modifier"] == "flow" and cfg["dispatch"] == "E1" and cfg["pump"] == "slow" and not cfg["boost"],
        "固定研究域",
    )
    gcfg = scenes["G"].data["cfg"]
    require(gcfg == dict(cfg, dt=gcfg["dt"], guard_inventory=True), "除步长和联合筛查外输入应相同")
    e1 = np.count_nonzero(plan.on & (plan.s.sector == 0))
    # Obtain each prefix from the application's existing mask maker. The lookup-only
    # conservative fraction is used to reconstruct a mask, never to change the pump
    # or the comparison policy. No extra optimization objective or random order.
    last = plan.on.copy()
    order = []
    controls = [Control("base", last.copy(), plan.pose.copy(), "静态起点")]
    counts = {k: s.data["branches"]["aps"]["commands"][0]["removed"] for k, s in scenes.items()}
    for n in range(1, max(counts.values()) + 1):
        trial, j = candidates(plan, dict(cfg, reserve=n / e1))
        on = trial[j].on.copy()
        moved = np.flatnonzero(on != last)
        require(len(moved) == 1 and not on[moved[0]], "镜单前缀不嵌套")
        order.append(
            dict(
                rank=n,
                kks=plan.s.kks[moved[0]],
                mirror_id=plan.s.model.field.ids[moved[0]],
                sector="E1",
                height_m=plan.pose[moved[0], 1],
                notice=NOTE,
            )
        )
        last = on
        controls.append(Control(f"cut{n}", on, plan.pose.copy(), "固定次序，离线逐面试算"))
        for k, count in counts.items():
            if count == n:
                require(np.array_equal(on, scenes[k].frame("aps", times[k][0])["mask"]), "参考动作不匹配")
    csv_out(root / "withdrawal-order.csv", order)
    rows = []
    frontier = {}
    # Prove the lower bound by explicitly rejecting all smaller prefixes on the
    # original grid. Refine every provisional pass through the first success.
    for lo in range(1, len(controls), 16):
        sizes = list(range(lo, min(lo + 16, len(controls))))
        bank = prepare(plan, cfg, fixed=[controls[0], *(controls[n] for n in sizes)])
        if lo == 1:
            sizes.insert(0, 0)
        for k, reference in scenes.items():
            if k in frontier:
                continue
            steps = [dt for dt in STEPS if dt <= reference.data["cfg"]["dt"]]
            systems = {}
            for dt in steps:
                settings = dict(cfg, dt=dt, guard_inventory=k == "G")
                view = SimpleNamespace(
                    **{**vars(bank), "cfg": settings, "sky": replace(bank.sky, cfg=settings)}
                )
                systems[dt] = (environment(view, cfg["tail"]), inventories(view) if k == "G" else [view])
            for n in sizes:
                if n > counts[k]:
                    break
                passed = True
                r0 = len(rows)
                for dt in steps:
                    obs, group = systems[dt]
                    for model in group:
                        j = 0 if n == 0 else n - lo + 1
                        events = [] if not n else [(times[k][0], j), (times[k][1], 0)]
                        replay = simulate(model, obs, 0, cfg["tail"], 0, plan.temp, events, details=False)
                        m = replay.summary
                        incomplete, _ = tail_check(model, replay, False)
                        ok = bool(m["passed"] and not incomplete)
                        require(m["valid"] and not incomplete, "截断或出域不能计作容量下界")
                        passed &= ok
                        rows.append(
                            dict(
                                case=k,
                                reference=keys[k],
                                prefix=n,
                                start=times[k][0],
                                end=times[k][1],
                                dt=dt,
                                plan_id=controls[n].plan,
                                kg=model.cfg["inventory"],
                                passed=ok,
                                min_left=m["min_left"],
                                peak_a=m["peak_a"],
                                peak_b=m["peak_b"],
                                online=int(controls[n].on.sum()),
                                energy=m["energy"],
                                notice=NOTE,
                            )
                        )
                    if not passed:
                        break
                if passed:
                    sample = rows[r0:]
                    lower = [r for r in rows if r["case"] == k and r["prefix"] == n - 1 and not r["passed"]]
                    require(
                        lower and len({x["prefix"] for x in rows if x["case"] == k and not x["passed"]}) == n,
                        "前序覆盖有缺口",
                    )
                    frontier[k] = dict(
                        reference=keys[k],
                        reference_count=counts[k],
                        from_s=times[k][0],
                        to_s=times[k][1],
                        prefix=n,
                        plan_id=controls[n].plan,
                        verified=len(sample),
                        online=sample[0]["online"],
                        min_left=min(r["min_left"] for r in sample),
                        peak=max(max(r["peak_a"], r["peak_b"]) for r in sample),
                        energy=sample[0]["energy"],
                        nominal_reference=reference.data["branches"]["aps"]["summary"]["energy"],
                        rejected=lower,
                    )
                    break
        csv_out(root / "samples.csv", rows)
        print(sizes[-1], len(rows), list(frontier), flush=True)
        if len(frontier) == len(scenes):
            break
    require(set(frontier) == set(scenes), "缺少可行前缀")
    result = dict(
        results=frontier,
        elapsed=time.perf_counter() - at,
        checks=len(rows),
        order=sha(root / "withdrawal-order.csv"),
        samples=sha(root / "samples.csv"),
        notice=NOTE,
        scope="仅比较 B、G 各自已执行的撤回时刻与原始 E1 排序。较小档至少一次未通过才排除。未检查其他次序、时刻或改瞄。",
    )
    write(root / "result.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    execute()
