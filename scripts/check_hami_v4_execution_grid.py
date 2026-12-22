"""Audit exported KKS packet clocks, resample pump response and re-integrate selected optical fields.

Uses only the issued commands and exported member log to reconstruct the endpoint states.
Never re-solves APS, changes an archive, or substitutes the fine clock for a failed sample.
"""

from __future__ import annotations

import argparse
import csv
import gzip
from collections import Counter
from dataclasses import replace
from itertools import groupby
from types import SimpleNamespace

import numpy as np

from cspaps.hami_v3.common import (
    NOTE,
    csv_out,
    heat,
    incident,
    key,
    location,
    means,
    sha,
)
from cspaps.hami_v4.execution import Slice, load_result, optical_timeline, prepare_scene
from cspaps.hami_v4.inventory import inventories, tail_check
from cspaps.hami_v4.physics import environment, simulate
from cspaps.hami_v4.plans import beams
from cspaps.hami_v4.resources import ensure_capacity, limit
from cspaps.hami_v4.spec import OUT, read, write

ROOT = OUT / "validation" / "execution"
SELECTED = {
    "G": ["w11", "w12", "w16", "gap", "refused10", "no-ack", "lag"],
    "B": ["w5", "w6", "w16"],
    "combined": ["w4", "refused2"],
    "W-guard": ["w192", "w256", "w512"],
}
FINE = [1 / 32, 1 / 64, 1 / 128]


def require(condition, msg):
    if not condition:
        raise ArithmeticError(msg)


def reconstruct_packets(scene, trial, keep):
    """Treat unknown ACK, refusal and time beyond the window as distinct states."""
    lookup = {id_: j for j, id_ in enumerate(scene.data["kks"])}
    damaged = set(trial["fault_kks"])
    path = OUT / "execution" / trial["run"] / trial["trial"] / "members.csv.gz"
    total = Counter()
    plans = []
    mode = None
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as f:
        groups = groupby(csv.DictReader(f), lambda r: (r["branch"], int(r["packet"])))
        for packet, ((branch, j), entries) in zip(trial["packets"], groups, strict=True):
            require((branch, j) == (packet["branch"], packet["packet"]), "错位批次")
            if mode != branch:
                mask, aim, _ = scene.controls[0]
                mask, aim = mask.copy(), aim.copy()
                mode = branch
                moved = set()
                bulk = None
            cmd_id = packet["command"]
            cmd = scene.data["branches"][mode]["commands"][cmd_id - 1]
            target, poses, _ = scene.controls[cmd["action"]]
            if cmd_id != bulk:
                bulk, moved = cmd_id, set()
            count = Counter()
            names = []
            for row in entries:
                require(
                    row["trial"] == trial["trial"]
                    and row["scene_sha"] == scene.signature
                    and row["run"] == trial["run"]
                    and int(row["command"]) == cmd_id,
                    "成员错位",
                )
                require(
                    float(row["request_s"]) == cmd["request"]
                    and float(row["scheduled_s"]) == cmd["effective"]
                    and float(row["due_s"]) == packet["due"],
                    "指令时钟",
                )
                require((float(row["ack_s"]) if row["ack_s"] else None) == packet["ack"], "回执时钟")
                kk = row["kks"]
                require(kk not in moved, "同一请求重复 KKS")
                moved.add(kk)
                names.append(kk)
                status = (
                    "pending"
                    if packet["due"] > scene.data["end"]
                    else "refused"
                    if kk in damaged
                    else "unconfirmed"
                    if not row["ack_s"]
                    else "effective"
                )
                require(row["status"] == status, "执行状态错误")
                total[status] += 1
                count[status] += 1
                if status in ("effective", "unconfirmed"):
                    i = lookup[kk]
                    require(float(row["effective_s"]) == packet["due"], "提前或错后执行")
                    if mask[i] != target[i]:
                        count["added" if target[i] else "removed"] += 1
                    elif mask[i] and np.any(aim[i] != poses[i]):
                        count["aimed"] += 1
                    else:
                        raise ArithmeticError("记录出现无动作镜")
                    mask[i], aim[i] = target[i], poses[i]
                else:
                    require(not row["effective_s"], "未执行镜不应推进")
            total["packets"] += 1
            require(
                names[0] == packet["first_kks"]
                and names[-1] == packet["last_kks"]
                and len(names) == packet["submitted"],
                "首末镜或镜数不符",
            )
            require(
                count["effective"] + count["unconfirmed"] == packet["applied"]
                and all(count[k] == packet[k] for k in ("refused", "added", "removed", "aimed")),
                "动作数量错误",
            )
            if packet["due"] <= scene.data["end"]:
                signature = key(aim, mask)
                require(
                    signature == packet["plan"] and mask.sum() == packet["online"], "逐镜回放与批次镜单不符"
                )
                total["verified"] += 1
                if keep and branch == "aps" and packet["applied"]:
                    plans.append(Slice(packet["due"], mask.copy(), aim.copy(), signature))
    return dict(
        (k, total[k]) for k in ("packets", "verified", "pending", "refused", "unconfirmed", "effective")
    ), plans


def direct(bank, sim, switches, row, cells):
    """Rebuild the complete field on both sides of changes. No mask subtraction."""
    times = {switches[0].second, switches[-1].second, 112}
    times.update([row["last_first"], row["peak_s"], sim.t[sim.values[:, 2].argmin()]])
    clocks = np.array([s.second for s in switches])
    for t in sorted(times):
        index = np.flatnonzero(sim.t == t)
        require(len(index) in (1, 2), "缺少检查时刻")
        for i in index:
            side = "left" if i == index[0] and len(index) == 2 else "right"
            j = clocks.searchsorted(t, side=side) - 1
            on, pose = (bank.plan.on, bank.plan.pose) if j < 0 else (switches[j].on, switches[j].pose)
            beam = beams(bank.s, pose)
            beam.power[:] *= on * bank.sky.at(sim.phase[i])
            fields = [incident(beam, g) for g in bank.s.grids]
            limits = [
                bank.sc.grid(g, bank.s.model.rec, means(sim.temp[i]), sim.flow[i]) for g in bank.s.grids
            ]
            q, l = np.concatenate(fields), np.concatenate(limits)
            gap = bank.sc.check * l - q
            k = gap.argmin()
            peak = np.array(
                [q.max(), (q / l).max(), gap[k], (l - q).min(), q[k], l[k], (bank.sc.work * l - q).min()]
            )
            diff = abs(peak - sim.values[i])
            max_load = abs(heat(fields[0], bank.s.grids[0]) - sim.load[i]).max()
            require(
                np.isfinite(diff).all() and diff.max() < 1e-7 and max_load < 1e-7,
                f"整张镜单直接重叠加不一致 {row['case']}/{t}/{side}: {peak} vs {sim.values[i]}",
            )
            offset = 0
            for mesh, g in enumerate(bank.s.grids):
                if k - offset < len(g.panel):
                    break
                offset += len(g.panel)
            cells.append(
                dict(
                    name=row["name"],
                    case=row["case"],
                    run=row["run"],
                    trial=row["trial"],
                    kg=row["kg"],
                    dt=row["dt"],
                    t=t,
                    side=side,
                    plan=key(pose, on),
                    online=int(on.sum()),
                    grids=len(fields),
                    cells=len(q),
                    mesh=mesh,
                    **location(g, k - offset),
                    peak=q.max(),
                    q=q[k],
                    afd=l[k],
                    min_left=gap[k],
                    max_error=diff.max(),
                    panel_heat_error_mw=max_load,
                    notice=NOTE,
                )
            )


def review(name, tag, trial, parent, switches, rows, cells):
    bank, events = optical_timeline(parent, switches, lambda _: None)
    cfg = parent.cfg
    stat = trial["branches"]["aps"]
    archived = {(r["dt"], r["kg"]): r for r in trial["samples"] if r["branch"] == "aps"}
    require(cfg["initial"] == "steady" and not stat["pending"], "只复核完整的 APS 端点试验")
    stages = [cfg["dt"], 1 / 16, *FINE]
    timings = {}
    for step in stages:
        params = dict(cfg, dt=step)
        view = SimpleNamespace(**{**vars(bank), "cfg": params, "sky": replace(bank.sky, cfg=params)})
        obs = environment(view, params["tail"])
        worst = None
        for model in inventories(view):
            kg = model.cfg["inventory"]
            sim = simulate(model, obs, 0, cfg["tail"], 0, bank.plan.temp, events, details=False)
            m = sim.summary
            require(
                np.isfinite(sim.values[:, 0]).all() and np.isfinite(sim.temp).all(), "存在无效光学或热状态"
            )
            truncated, _ = tail_check(model, sim, False)
            passed = bool(m["passed"] and not truncated)
            require(abs(m["energy"] - stat["heat"]) < 1e-7, "固定时钟改变热量")
            if step not in FINE:
                ref = archived[step, kg]
                for metric in ("peak_a", "peak_b", "min_left", "energy"):
                    require(abs(m[metric] - ref[metric]) < 1e-7, "重建与正式口径不一致")
                require(passed == (ref["thermal_optical"] and not ref["truncated"]), "正式样本判定不匹配")
            k = sim.temp[:, :, -1].max(axis=1).argmax()
            row = dict(
                name=name,
                case=tag,
                run=trial["run"],
                trial=trial["trial"],
                kg=kg,
                dt=step,
                required=cfg["guard_inventory"] or kg == cfg["inventory"],
                last_first=stat["first_command_last"],
                peak=max(m["peak_a"], m["peak_b"]),
                peak_s=sim.t[k],
                peak_a=m["peak_a"],
                peak_b=m["peak_b"],
                min_left=m["min_left"],
                energy=m["energy"],
                truncated=truncated,
                valid=m["valid"],
                physical_complete=passed,
                execution_ok=stat["execution_ok"],
                old_sample=step not in FINE,
                passed=bool(passed and stat["execution_ok"]),
                notice=NOTE,
            )
            rows.append(row)
            if row["required"] and (worst is None or row["peak"] > worst[0]["peak"]):
                worst = (row, sim)
            del sim
        timings[str(step)] = worst[0]["peak"]
        if step == stages[-1]:
            direct(bank, worst[1], switches, worst[0], cells)
        del worst, obs
    required = [r for r in rows if r["case"] == tag and r["required"] and not r["old_sample"]]
    report = dict(
        archived=stat["passed"],
        fine=all(r["passed"] for r in required),
        fine_thermal_optical=all(r["physical_complete"] for r in required),
        peak_by_dt=timings,
        fine_worst=max(r["peak"] for r in required),
        fine_min=min(r["min_left"] for r in required),
    )
    report["combined"] = bool(report["archived"] and report["fine"])
    print(name, tag, report, flush=True)
    return report


def run_case(name):
    index = read(ROOT / name / "checked.json")
    scene, parent = prepare_scene(index["run"], notify=print)
    dest = ROOT / "grid" / name
    dest.mkdir(exist_ok=True, parents=True)
    require(index["scene"] == scene.signature, "工况不一致")
    jobs, rows, cells = [], [], []
    stats = {}
    for tag in [*SELECTED[name], *sorted(set(index["trials"]) - set(SELECTED[name]))]:
        trial = load_result(index["run"], scene.signature, index["trials"][tag])
        totals, switches = reconstruct_packets(scene, trial, tag in SELECTED[name])
        jobs.append(
            dict(
                name=name,
                case=tag,
                run=trial["run"],
                trial=trial["trial"],
                **totals,
                hash=trial["files"]["members.csv.gz"],
                notice=NOTE,
            )
        )
        if tag in SELECTED[name]:
            stats[tag] = review(name, tag, trial, parent, switches, rows, cells)
            csv_out(dest / "samples.csv", rows)
            csv_out(dest / "direct.csv", cells)
    csv_out(dest / "packets.csv", jobs)
    result = dict(
        name=name,
        run=scene.data["id"],
        signature=scene.signature,
        cases=stats,
        trials=len(jobs),
        packets=sum(x["packets"] for x in jobs),
        completed=sum(x["verified"] for x in jobs),
        counts={k: sum(r[k] for r in jobs) for k in ("effective", "refused", "unconfirmed", "pending")},
        samples=len(rows),
        direct=len(cells),
        cells=sum(x["cells"] for x in cells),
        max_error=max(r["max_error"] for r in cells),
        max_mw=max(r["panel_heat_error_mw"] for r in cells),
        files={p.name: sha(p) for p in dest.glob("*.csv")},
        notice=NOTE,
    )
    write(dest / "checked.json", result)
    print(name, "OK", result["trials"], result["packets"], result["cells"], result["max_error"])


def main():
    limit()
    ensure_capacity(OUT, 6)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", default=list(SELECTED))
    args = parser.parse_args()
    for name in args.names:
        run_case(name)


if __name__ == "__main__":
    main()
