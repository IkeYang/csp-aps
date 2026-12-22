"""Validate same-KKS E1 request retiming. Keep unchanged holds and the matching conservative comparator."""

from __future__ import annotations

import argparse
import csv
import gzip
import time

from cspaps.hami_v3.common import NOTE, csv_out, sha
from cspaps.hami_v4 import paced
from cspaps.hami_v4.execution import load_result, prepare_scene, replay_track
from cspaps.hami_v4.resources import limit
from cspaps.hami_v4.spec import OUT, read, write

ROOT = OUT / "validation" / "paced"


def require(x, msg):
    if not x:
        raise ArithmeticError(msg)


def members(path):
    with gzip.open(path / "members.csv.gz", "rt", encoding="utf-8-sig", newline="") as stream:
        return [
            (r["packet"], r["command"], r["kks"], r["status"])
            for r in csv.DictReader(stream)
            if r["branch"] == "aps"
        ]


def check(scene, parent, ref, result):
    trial, run = ref["trial"], ref["run"]
    directory = paced.directory(run, trial) / result["pace"]
    fixed = members(OUT / "execution" / run / trial)
    fresh = members(directory)
    require(fresh == fixed[: len(fresh)], "KKS 顺序与参照不一致")
    req = result["requests"]
    same = paced.retimed(scene, req)
    # Rebuild from scratch with only the weather knots touched by the executed packets.
    # This path never has access to the full prediction bank or alternative candidates.
    stat, packets, samples = replay_track(parent, same, "aps", ref["params"], paced.EMPTY, lambda _: None)
    require(len(fresh) == stat["moves"] and len(result["packets"]) == len(packets), "执行记录缺项")
    for a, b in zip(packets, result["packets"], strict=True):
        require(
            all(a[k] == b[k] for k in ("effective", "ack", "due", "first_kks", "last_kks", "plan")),
            "重放批次差异",
        )
    require(stat["passed"] == result["outcome"]["passed"] and not result["timed_out"], "判定差异或超时")
    delta = 0.0
    for a, b in zip(samples, result["samples"], strict=True):
        require(
            all(a[k] == b[k] for k in ("kg", "dt", "valid", "thermal_optical", "truncated", "primary")),
            "样本不匹配",
        )
        delta = max(
            delta,
            max(
                abs(a[k] - b[k])
                for k in (
                    "peak_a",
                    "peak_b",
                    "energy",
                    "min_left",
                    "peak_fd",
                    "optical_s",
                    "temperature_s",
                    "min_online",
                    "mean_online",
                )
            ),
        )
    require(delta < 1e-7, "独立重放时钟差异")
    log = result["decisions"]
    require(
        [d["issue"] for d in log if d["issued"]] == req
        and [d["issue"] for d in log] == list(range(0, scene.data["end"], result["period"])),
        "发令记录不符",
    )
    for d in log:
        choices = [r for r in result["candidates"] if r["issue"] == d["issue"]]
        valid = [x for x in choices if x["passed"]]
        chosen = [x for x in choices if x["selected"]]
        require(len(choices) == 1 + d["considered"] and len(chosen) == int(bool(valid)), "候选缺失")
        if valid:
            require(chosen == [max(valid, key=paced.rank)], "没有取窗口内最优可行时机")
        if d["issued"]:
            require(not d["pending"] and chosen[0]["request"] == d["issue"], "提前执行未来命令")
        for r in choices:
            if not r["commands"]:
                continue
            t = r["request"]
            require(d["issue"] <= t <= d["end"] and t % 15 == 0, "请求超出预测范围")
    for j in range(1, len(req)):
        require(req[j] >= max(p["ack"] for p in packets if p["command"] == j), "未等到回执")
    allowed = stat["passed"] and ref["branches"]["conservative"]["passed"]
    require(
        allowed == result["comparison_allowed"] and allowed == (result["gain_mwh"] is not None), "收益比较"
    )
    if allowed:
        require(
            abs(result["gain_mwh"] - stat["heat"] + ref["branches"]["conservative"]["heat"]) < 1e-8,
            "保守参照错位",
        )
    return delta, len(fresh)


def perform(name, fresh=False):
    index = read(OUT / "validation" / "execution" / name / "checked.json")
    scene, parent = prepare_scene(index["run"], notify=print)
    rows = []
    for tag, trial in index["trials"].items():
        ref = load_result(index["run"], scene.signature, trial)
        params = ref["params"]
        if params["miss_ack"] or params["refuse"] or not ref["branches"]["aps"]["execution_ok"]:
            continue
        r = None if fresh else paced.load_paced(ref)
        if not r:
            tic = time.perf_counter()
            result = paced.calculate(scene, parent, ref)
            r = paced.save(scene, ref, result, paced.new_id("PACE"), time.perf_counter() - tic)
        r = paced.load_paced(ref, r["pace"])
        delta, n = check(scene, parent, ref, r)
        old = ref["branches"]["aps"]
        a = r["outcome"]
        requests = r["requests"] + [None, None]
        current = dict(
            case=name,
            profile=tag,
            run=index["run"],
            trial=trial,
            pace=r["pace"],
            scene_sha=scene.signature,
            execution_sha=ref["seal"],
            seal=r["seal"],
            **params,
            guard=r["guard"],
            mirrors=r["mirrors"],
            members=n,
            batches=a["packets"],
            original_start=r["original"][0],
            original_return=r["original"][1],
            original_peak=old["peak"],
            original_gap=old["worst_gap"],
            original_passed=old["passed"],
            original_heat=old["heat"],
            request=requests[0],
            restore=requests[1],
            start=a["effective_start"],
            last=a["first_command_last"],
            finish=a["effective_last"],
            peak=a["peak"],
            gap=a["worst_gap"],
            passed=a["passed"],
            complete=a["complete"],
            all_mass=a["all_inventory"],
            samples=len(r["samples"]),
            required=a["samples"],
            min_online=a["min_online"],
            max_parallel=a["max_parallel"],
            conservative_ok=ref["branches"]["conservative"]["passed"],
            heat=a["heat"],
            gain=r["gain_mwh"],
            candidates=sum(d["considered"] for d in r["decisions"]),
            decision_max_s=max(d["elapsed_s"] for d in r["decisions"]),
            elapsed_s=r["elapsed"],
            error=delta,
            notice=NOTE,
        )
        print(
            name,
            tag,
            r["pace"],
            r["requests"],
            old["peak"],
            a["peak"],
            a["passed"],
            r["gain_mwh"],
            delta,
            flush=True,
        )
        rows.append(current)
        csv_out(ROOT / name / "summary.csv", rows)
    write(
        ROOT / name / "checked.json",
        dict(
            run=index["run"],
            signature=scene.signature,
            trials={r["profile"]: dict(trial=r["trial"], pace=r["pace"], seal=r["seal"]) for r in rows},
            sha=sha(ROOT / name / "summary.csv"),
            samples=sum(r["samples"] for r in rows),
            total=len(rows),
            earlier=sum((r["request"] or 0) < r["original_start"] and r["request"] is not None for r in rows),
            passed=sum(r["passed"] for r in rows),
            rescued=sum(r["passed"] and not r["original_passed"] for r in rows),
            lost=sum(not r["passed"] and r["original_passed"] for r in rows),
            members=sum(r["members"] for r in rows),
            max_error=max(r["error"] for r in rows),
            max_decision=max(r["decision_max_s"] for r in rows),
        ),
    )


if __name__ == "__main__":
    limit()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", default=["G", "B", "combined"])
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    for entry in args.cases:
        perform(entry, args.fresh)
