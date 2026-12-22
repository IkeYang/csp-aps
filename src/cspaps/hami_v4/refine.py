"""Retest the same issued commands at decreasing time steps. Never mutate a published run."""

from __future__ import annotations

import os
import tempfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..hami_v3.common import NOTE, csv_out, incident, key, sha
from .archive import folder_for
from .exchange import load_scene
from .field import Control, prepare
from .inventory import inventories, tail_check
from .physics import environment, simulate
from .plans import Plan, beams, static_snapshot
from .resources import ensure_capacity
from .spec import OUT, digest, normalize, read, source_hash, write

# For this diagnostic the outer planning cadence is frozen. Only plant/weather sampling changes.
STEPS = (1.0, 0.5, 0.25, 0.125, 0.0625)
TRACKS = ("hold", "conservative", "aps")


def folder(identifier):
    return OUT / "refinements" / folder_for(identifier).name


def saved(identifier, signature):
    dest = folder(identifier)
    if not (dest / "result.json").is_file():
        return None
    data = read(dest / "result.json")
    seal = data.pop("seal")
    if (
        data["id"] != identifier
        or data["scene_sha"] != signature
        or digest(data) != seal
        or sha(dest / "samples.csv") != data["samples_sha"]
    ):
        raise ValueError("固定动作复核与原始场景不匹配")
    return dict(data, seal=seal)


def reviewed(meta):
    """Keep the original signed traces intact and expose an explicit post-check decision."""
    identifier = meta["id"]
    signature = meta["files"]["scene.json"]
    report = saved(identifier, signature)
    if report is None:
        return None
    status = report["stats"]
    summary = meta["summary"]
    # Read by name. Canonical JSON serialization sorts keys and loses insertion order.
    modes = ("hold", "conservative", "fixed", "aps") if "fixed" in status else TRACKS
    if set(status) != set(modes) or set(summary) != set(modes):
        raise ValueError("复核与归档的分支不完整或不一致")
    passed = {k: bool(status[k]["passed"] and summary[k]["passed"]) for k in status}
    comparable = passed["aps"] and passed["conservative"] and summary["aps"].get("gain_mwh") is not None
    rows = []
    for mode in modes:
        metrics, check = summary[mode], status[mode]
        rows.append(
            dict(
                id=identifier,
                scenario=meta["scenario_id"],
                branch=mode,
                passed=passed[mode],
                original_passed=metrics["passed"],
                valid=metrics["valid"],
                guard=report["guard"],
                nominal_kg=report["inventory"],
                min_dt_s=min(report["steps"]),
                required_cases=check["samples"],
                failed_cases=check["failed_count"],
                all_inventories=check["all_inventory"],
                peak_c=check["peak_c"],
                min_left_kw_m2=check["min_left"],
                mean_online=metrics["mean_online"],
                min_online=metrics["min_online"],
                changes=metrics["changed"],
                energy_mwh_th=metrics["energy"],
                comparison_allowed=comparable,
                gain_mwh_th=metrics["gain_mwh"] if mode == "aps" and comparable else None,
                scene_sha=signature,
                refinement_seal=report["seal"],
                notice=NOTE,
            )
        )
    return dict(report, outcomes=rows)


def reconstruct(scene, notify, *, base_only=False):
    d = scene.data
    if d["origin"] != "V4":
        raise ValueError("此复核只适用于带执行时钟的 V4 归档")
    cfg, sc = normalize(d["cfg"])
    s = static_snapshot(cfg)
    if (
        sc.id != d["scenario"]["id"]
        or s.signature != d["input_id"]
        or not np.array_equal(s.kks, d["kks"])
        or not np.array_equal(s.available, scene.available)
        or not np.array_equal(s.model.field.xyz, scene.xyz)
    ):
        raise ValueError("复核输入、限值或镜序已改变")
    initial = d["static"]
    mask, pose, _ = scene.controls[0]
    if key(pose, mask) != initial["plan_id"]:
        raise ValueError("名义静态方案与归档初态不一致")
    beam = beams(s, pose, on=mask)
    plan = Plan(
        s,
        sc,
        pose,
        mask,
        np.array(cfg["flow"]),
        np.array(initial["steady"]),
        [incident(beam, g, mask) for g in s.grids],
        initial,
    )
    if "pacing" in d and not base_only:
        raise ValueError("分批回放须按实际生效序列复核")
    ids = (
        [0]
        if base_only
        else sorted({0} | {c["action"] for mode in TRACKS for c in d["branches"][mode]["commands"]})
    )
    # The scene can include unexecuted prediction candidates. Only controls actually
    # submitted are kept. Avoid assuming any nested subtraction order.
    fixed = []
    for j in ids:
        on, angles, _ = scene.controls[j]
        if key(angles, on) != d["controls"][str(j)]["plan"]:
            raise ValueError("已执行镜单不一致")
        fixed.append(Control("replay" + str(j), on, angles, "固定原始指令"))
    bank = prepare(plan, cfg, notify, fixed=fixed)
    for i, j in enumerate(ids):
        if not np.allclose(
            bank.display[i], scene.controls[j][-1].reshape(bank.display[i].shape), atol=1e-7, rtol=0
        ):
            err = np.max(np.abs(bank.display[i] - scene.controls[j][-1].reshape(bank.display[i].shape)))
            raise ValueError(f"天气节点热图与归档不一致 · 镜单 {j} · 最大差 {err:.9g} kW/m²")
    if not np.array_equal(scene.knots, bank.sky.knots) or not np.array_equal(scene.unit, bank.sky.trans):
        raise ValueError("逐镜天气输入与归档不一致")
    return bank, ids


def check_summary(s, b):
    for k in (
        "energy",
        "peak_a",
        "peak_b",
        "min_left",
        "peak_fd",
        "max_afd",
        "optical_s",
        "temperature_s",
    ):
        v, w = s.get(k), b.get(k)
        if v is None and w is None:
            continue
        if v is None or w is None or not np.isclose(v, w, rtol=0, atol=1.0e-6):
            raise ValueError("原始时间步长复核与已执行分支不一致 · " + k)


def aggregate(rows, guard):
    stats = {}
    modes = tuple(dict.fromkeys(r["branch"] for r in rows))
    if not set(TRACKS).issubset(modes) or set(modes).difference(TRACKS, {"fixed"}):
        raise ValueError("固定动作复核缺少完整分支或含未知分支")
    for mode in modes:
        samples = [r for r in rows if r["branch"] == mode]
        main = [r for r in samples if r["nominal"] or guard]
        if not main:
            raise ValueError("固定动作复核缺少完整分支")
        stats[mode] = dict(
            passed=all(r["passed"] for r in main),
            all_inventory=all(r["passed"] for r in samples),
            peak_c=max(max(r["peak_a"], r["peak_b"]) for r in main),
            min_left=min((r["min_left"] for r in main if r["min_left"] is not None), default=None),
            failed_count=sum(not r["passed"] for r in main),
            samples=len(main),
        )
    return stats


def check(identifier, notify=print, *, expected=None):
    root = folder_for(identifier)
    notify("校验已执行的镜单、姿态和初态")
    scene = load_scene(root, identifier, expected)
    if "pacing" in scene.data:
        from .timed_scene import check_timed

        return check_timed(scene, notify)
    if "motion" in scene.data:
        from .slew import recheck

        return recheck(scene, notify)
    bank, ids = reconstruct(scene, notify)
    d = scene.data
    cfg = bank.cfg
    start = bank.plan.temp if cfg["initial"] == "steady" else np.asarray(cfg["initial_outlets"], float)
    dest = folder(identifier)
    dest.mkdir(parents=True, exist_ok=True)
    ensure_capacity(dest)
    steps = [dt for dt in STEPS if dt <= cfg["dt"]]
    records = []
    for dt in steps:
        notify(f"固定动作时刻 · {dt} s 步长 · 三分支与多档库存")
        options = dict(cfg, dt=dt)
        view = SimpleNamespace(**{**vars(bank), "cfg": options, "sky": replace(bank.sky, cfg=options)})
        obs = environment(view, cfg["tail"])
        models = inventories(view)
        for mode in TRACKS:
            branch = d["branches"][mode]
            events = [(c["effective"], ids.index(c["action"])) for c in branch["commands"]]
            pending = any(t > cfg["tail"] for t, a in events)
            for j, b in enumerate(models):
                replay = simulate(b, obs, 0, cfg["tail"], 0, start, events)
                summary = replay.summary
                if j == 0 and dt == cfg["dt"]:
                    check_summary(summary, branch["summary"])
                incomplete, movement = tail_check(b, replay, pending)
                records.append(
                    dict(
                        branch=mode,
                        dt=dt,
                        kg=b.cfg["inventory"],
                        nominal=(j == 0),
                        passed=bool(summary["passed"] and not incomplete),
                        truncated=incomplete,
                        movement=movement,
                        **{
                            k: summary[k]
                            for k in (
                                "min_left",
                                "peak_a",
                                "peak_b",
                                "peak_a_s",
                                "peak_b_s",
                                "valid",
                                "first",
                                "first_constraint",
                                "energy",
                                "optical_s",
                                "raw_s",
                                "temperature_s",
                            )
                        },
                    )
                )
    return save_check(scene, steps, records)


def save_check(scene, steps, records):
    d = scene.data
    cfg = d["cfg"]
    identifier = d["id"]
    dest = folder(identifier)
    dest.mkdir(parents=True, exist_ok=True)
    stats = aggregate(records, cfg["guard_inventory"])
    for mode in stats:
        stats[mode]["passed"] &= bool(d["branches"][mode]["summary"]["passed"])
    result = dict(
        id=identifier,
        scene_sha=scene.signature,
        origin_step=d.get("motion", {}).get("display_dt", cfg["dt"]),
        guard=cfg["guard_inventory"],
        inventory=cfg["inventory"],
        steps=steps,
        stats=stats,
        records=records,
        notice=NOTE,
        source=source_hash(),
    )
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        staging = Path(tmp)
        csv_out(
            staging / "samples.csv",
            [dict(id=identifier, scene_sha=scene.signature, notice=NOTE, **r) for r in records],
        )
        result["samples_sha"] = sha(staging / "samples.csv")
        result["seal"] = digest(result)
        write(staging / "result.json", result)
        for f in ("samples.csv", "result.json"):
            os.replace(staging / f, dest / f)
    return saved(identifier, scene.signature)
