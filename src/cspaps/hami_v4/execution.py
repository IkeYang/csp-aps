"""Replay issued APS requests on a bounded, deterministic actuator queue.

No new strategy decisions are taken. Full-batch reference results remain sealed.
Command order is FIFO across requests, KKS order within each request. Endpoints
change only at actual batch completion. No ray sweep or field controller is modeled.
"""

from __future__ import annotations

import csv
import gzip
import os
import time
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np

from ..hami_v3.common import NOTE, csv_out, heat, incident, key, sha
from .archive import folder_for, new_id, safe_id
from .exchange import load_scene
from .field import delta_indices, project, supports
from .inventory import inventories, tail_check
from .physics import environment, simulate
from .plans import beams
from .refine import STEPS, TRACKS, check_summary, reconstruct
from .resources import ensure_capacity
from .spec import OUT, VERSION, clean, digest, read, source_hash, write

PARAMS = dict(capacity=64, spacing=1, extra=0, refuse=0, miss_ack=False)
ORDER = "同一请求按 KKS 升序，重新投镜与基准改瞄恢复按降序。跨请求先进先出。"
DEFAULTS = (("capacity", 1, 14500), ("spacing", 1, 60), ("extra", 0, 200), ("refuse", 0, 14500))


def settings(options):
    if not isinstance(options, dict) or set(options) - set(PARAMS):
        raise ValueError("执行试算参数不匹配")
    data = {**PARAMS, **options}
    for k, lo, hi in DEFAULTS:
        if type(data[k]) is not int or not lo <= data[k] <= hi:
            raise ValueError(f"{k} 需要 {lo} 至 {hi} 范围内的整数")
    if type(data["miss_ack"]) is not bool:
        raise ValueError("缺回执选项无效")
    return data


def changed(on, pose, target, angles):
    return np.flatnonzero((on != target) | (on & target & np.any(pose != angles, axis=1)))


def ordered(rows, kks, reverse=False):
    idx = rows[np.argsort(kks[rows], kind="stable")]
    return idx[::-1] if reverse else idx


def blocked(scene, cfg):
    """Use one identical physical fault set across all strategy branches."""
    n = cfg["refuse"]
    if n == 0:
        return np.empty(0, dtype=int)
    cmds = scene.data["branches"]["aps"]["commands"]
    if not cmds:
        raise ValueError("APS 没有动作，无法指定拒动镜")
    on, pose, _ = scene.controls[0]
    target, angles, _ = scene.controls[cmds[0]["action"]]
    keys = ordered(changed(on, pose, target, angles), np.array(scene.data["kks"]))
    if n > len(keys):
        raise ValueError(f"拒动镜数超过 APS 首次计划动作数 {len(keys)}")
    return keys[:n]


@dataclass
class Slice:
    second: int
    on: np.ndarray
    pose: np.ndarray
    label: str


def queue(scene, branch, cfg, failed):
    """The three branches use the same command throughput, added lag and faulty KKS."""
    end = scene.data["end"]
    kks = np.array(scene.data["kks"])
    base, base_pose, _ = scene.controls[0]
    on, pose = base.copy(), base_pose.copy()
    deny = np.zeros(len(on), bool)
    deny[failed] = True
    ready = 0
    switches = []
    jobs = []
    active = []
    moved = set()
    for no, cmd in enumerate(scene.data["branches"][branch]["commands"], 1):
        target, angles, _ = scene.controls[cmd["action"]]
        idx = changed(on, pose, target, angles)
        # A re-entry after a cut is the reverse of the same stable list. No
        # actual future weather, hottest-cell ranking or hindsight is used.
        returning = not len(changed(base, base_pose, target, angles)) or (
            len(idx) > 0 and (target[idx] & ~on[idx]).all()
        )
        idx = ordered(idx, kks, returning)
        earliest = cmd["effective"] + cfg["extra"]
        for offset in range(0, len(idx), cfg["capacity"]):
            batch = idx[offset : offset + cfg["capacity"]]
            t = max(earliest, ready)
            ready = t + cfg["spacing"]
            admitted = batch[~deny[batch]]
            rejected = batch[deny[batch]]
            prior = on[admitted].copy()
            start = t - (cmd["effective"] - cmd["start"])
            completed = t <= end
            # This copy records the eventual FIFO target, so following requests
            # cannot jump a still pending batch. Nothing past end is applied.
            on[admitted] = target[admitted]
            pose[admitted] = angles[admitted]
            applied = len(admitted) if completed else 0
            adds = int((~prior & on[admitted]).sum())
            drops = int((prior & ~on[admitted]).sum())
            ack = t + (cmd["ack"] - cmd["effective"])
            lost = bool(cfg["miss_ack"] and not jobs)
            if applied:
                moved.update(admitted.tolist())
                switches.append(Slice(t, on.copy(), pose.copy(), key(pose, on)))
            if len(admitted) and start < end:
                active.extend([(start, len(admitted)), (t, -len(admitted))])
            jobs.append(
                dict(
                    command=no,
                    packet=len(jobs) + 1,
                    request=cmd["request"],
                    scheduled=cmd["effective"],
                    start=start,
                    due=t,
                    effective=t if applied else None,
                    ack=ack if not lost and ack <= end else None,
                    missing_ack=lost and ack <= end,
                    pending=not completed or ack > end,
                    submitted=len(batch),
                    applied=applied,
                    refused=len(rejected) if completed else 0,
                    added=adds if completed else 0,
                    removed=drops if completed else 0,
                    aimed=applied - adds - drops if completed else 0,
                    online=int(on.sum()) if completed else None,
                    plan=key(pose, on) if completed else None,
                    first_kks=kks[batch[0]],
                    last_kks=kks[batch[-1]],
                    members=batch.tolist(),
                    denied=rejected.tolist(),
                )
            )
    parallel = live = 0
    for t, count in sorted(active):
        if t > end:
            break
        live += count
        parallel = max(parallel, live)
    stats = dict(
        packets=len(jobs),
        moves=sum(r["applied"] for r in jobs),
        unique=len(moved),
        rejected=sum(r["refused"] for r in jobs),
        missing=sum(int(r["missing_ack"]) for r in jobs),
        pending=any(r["pending"] for r in jobs),
        max_parallel=parallel,
        effective_start=switches[0].second if switches else None,
        effective_last=switches[-1].second if switches else None,
        first_command_last=max((r["due"] for r in jobs if r["command"] == 1), default=None),
        worst_latency=max((r["due"] - r["request"] for r in jobs), default=None),
        extra_wait=max((r["due"] - r["scheduled"] for r in jobs), default=None),
    )
    return switches, jobs, stats


def optical_timeline(parent, switches, notify, *, full_knots=False, capture=False):
    """Rebuild actual optics in time order; bound peak RAM by active knot spans.

    Store only weather knots bracketing each applied list. Each mask is applied
    at most once and spans adjacent segments. Weather phase is non-decreasing.
    At most two extra knot fields per action are needed. Do not retain a dense
    [actions x all weather knots x all receiver cells] array for a fixed replay.
    The optional timing search needs all phases for each intermediate mask.
    Its scratch space is checked separately before any large allocation.
    """
    s, plan, sky, sc = parent.s, parent.plan, parent.sky, parent.sc
    end = parent.cfg["tail"]
    times = [0] + [v.second for v in switches] + [end]
    if np.any(np.diff(times) < 0) or any(t <= 0 for t in times[1:]):
        raise ValueError("分批时钟次序无效")
    rec = s.model.rec
    grids = (*s.grids, parent.witness)
    shape = np.concatenate([sc.shape(g.panel, (g.cell_z - rec.bottom) / rec.height) for g in s.grids]
                           + [sc.shape(parent.witness.panel, parent.witness.u)])
    panel = np.concatenate([g.panel for g in grids])
    gridsize = len(s.grids[0].panel)
    row_bytes = len(shape) * 8
    nk = len(sky.knots)
    fields = len(switches) * (nk if full_knots else 2)
    estimate = (fields + 5 * nk + 10) * row_bytes / 2**30
    if full_knots and estimate > 6:
        raise MemoryError("重选时机需要的光学网格超过 6 GiB，请增大每批镜数")
    ensure_capacity(OUT, estimate + 2)
    current_on = plan.on
    origin = plan.pose
    current_pose = origin
    beam = previous = beams(s, origin, on=current_on)
    # The unmodified, verified nominal field is shared only inside this one
    # immutable scene. It is never reused across scenarios or requests.
    if not hasattr(parent, "anchor_fields"):
        initial = np.concatenate([*plan.q, incident(beam, parent.witness, current_on)])
        online = np.flatnonzero(plan.on)
        ref = np.array([initial - project(beam, online, 1 - light, grids) for light in sky.trans])
        np.maximum(ref, 0, out=ref)
        if np.max(np.abs(parent.display[0] - ref[:, :gridsize])) > 1e-7:
            raise ValueError("分批试算的基准光斑与原场景不一致")
        parent.anchor_supports = supports(ref, shape, panel, sc.check, sc.work)
        ref.setflags(write=False)
        parent.anchor_fields = ref
    q = parent.anchor_fields.copy()
    spans = [(0, parent.anchor_fields)]
    candidates = [parent.anchor_supports]
    events = []
    thermal = [parent.thermal[0]]
    counts = [int(plan.on.sum())]
    labels = [None]
    images = [(0, parent.display[0])]
    for j, item in enumerate(switches, 1):
        if j == 1 or j % 20 == 0:
            notify(f"逐批叠加 · {j}/{len(switches)}")
        lo, hi = (0, nk - 2) if full_knots else sky.interval(sky.phase(np.asarray(times[j : j + 2])))[0]
        # Include the following anchor for the same-time left and right states.
        until = hi + 2
        on, pose = item.on, item.pose
        restored = not len(changed(on, pose, plan.on, origin))
        subsequent = beam if restored else beams(s, pose, on=on)
        remove, add = delta_indices(previous, subsequent, current_on, on, current_pose, pose)
        if restored:
            q[lo:] = spans[0][1][lo:]
        elif not on.any():
            q[lo:] = 0
        else:
            for a in range(lo, nk):
                light = sky.trans[a]
                if len(remove):
                    q[a] -= project(previous, remove, light, grids)
                if len(add):
                    q[a] += project(subsequent, add, light, grids)
                if sc.table:
                    q[a, -len(parent.witness.panel):] = incident(subsequent, parent.witness, on * light)
            if q[lo:].min() < -1e-7:
                raise ArithmeticError("分批叠加产生异常负入射")
            np.maximum(q[lo:], 0, out=q[lo:])
        previous, current_on, current_pose = subsequent, on, pose
        if restored:
            events.append((item.second, 0))
            continue
        chunk = q[lo:until].copy()
        if capture:
            images.append((int(lo), chunk[:, :gridsize].copy()))
        candidates.append(supports(chunk, shape, panel, sc.check, sc.work))
        loads = np.full_like(parent.thermal[0], np.nan)
        loads[lo:until] = np.asarray([heat(r[:gridsize], s.grids[0]) for r in chunk])
        thermal.append(loads)
        events.append((item.second, len(spans)))
        spans.append((lo, chunk))
        labels.append(item.label)
        counts.append(int(on.sum()))
    valid = np.unique(np.concatenate(candidates))
    # NaN protects unused regions. Never fall back to a nominal or future list.
    first = (len(spans), nk, len(valid))
    need = np.prod(first) * 8 / 2**30
    if need > 5:
        raise MemoryError("分批试算网格过大，请增加每批镜数或缩短工况")
    ensure_capacity(OUT, need + 1)
    compact = np.full(first, np.nan)
    for i, (lo, field) in enumerate(spans):
        compact[i, lo : lo + len(field)] = field[:, valid]
    bank = SimpleNamespace(
        **{
            **vars(parent),
            "thermal": np.array(thermal),
            "counts": np.array(counts),
            "panel": panel[valid],
            "shape": shape[valid],
            "lookup": valid,
            "q": compact,
            "execution_labels": labels,
            "images": images if capture else None,
        }
    )
    return bank, events


def replay_track(parent, scene, branch, cfg, failed, notify):
    switches, jobs, stats = queue(scene, branch, cfg, failed)
    nominal = parent.cfg
    start = (
        parent.plan.temp if nominal["initial"] == "steady" else np.asarray(nominal["initial_outlets"], float)
    )
    original = scene.data["branches"][branch]
    label = {"aps": "智能 APS", "hold": "保持原计划", "conservative": "模拟保守"}[branch]
    notify(f"{label} · {len(jobs)} 批 / {len(switches)} 次状态切换")
    if switches:
        bank, events = optical_timeline(parent, switches, lambda msg: notify(label + " · " + msg))
    else:
        bank, events = parent, []
    return audit_track(
        bank,
        events,
        jobs,
        stats,
        branch,
        start,
        reference=original if (
            "summary" in original and not cfg["extra"] and not cfg["refuse"]
            and cfg["capacity"] == 14500 and cfg["spacing"] == 1
        ) else None,
    )


def audit_track(bank, events, jobs, stats, branch, start, *, reference=None):
    """Recheck the *same* batch endpoints, including failure states, at each finer clock."""
    nominal = bank.cfg
    rows = []
    for dt in STEPS:
        if dt > nominal["dt"]:
            continue
        params = dict(nominal, dt=dt)
        view = SimpleNamespace(**{**vars(bank), "cfg": params, "sky": replace(bank.sky, cfg=params)})
        obs = environment(view, nominal["tail"])
        for j, model in enumerate(inventories(view)):
            sim = simulate(model, obs, 0, nominal["tail"], 0, start, events)
            if (
                not np.isfinite(sim.load).all()
                or not np.isfinite(sim.values[:, 0]).all()
                or not np.isfinite(sim.temp).all()
            ):
                raise ArithmeticError("分批时钟缺少光学或热工数据")
            if not j and dt == nominal["dt"] and reference is not None:
                check_summary(sim.summary, reference["summary"])
            s = sim.summary
            incomplete, _ = tail_check(
                model, sim, stats["pending"] and any(v["due"] > nominal["tail"] for v in jobs)
            )
            row = {
                k: s[k]
                for k in (
                    "first",
                    "first_constraint",
                    "valid",
                    "energy",
                    "peak_a",
                    "peak_b",
                    "peak_a_s",
                    "peak_b_s",
                    "max_afd",
                    "min_left",
                    "min_raw",
                    "optical_s",
                    "temperature_s",
                    "raw_s",
                    "tight_s",
                    "peak_fd",
                    "min_online",
                    "mean_online",
                )
            }
            row.update(
                branch=branch,
                dt=dt,
                kg=model.cfg["inventory"],
                primary=j == 0 or nominal["guard_inventory"],
                thermal_optical=s["passed"],
                truncated=incomplete,
                panel=(s["worst"] or {}).get("panel"),
                az_deg=(s["worst"] or {}).get("az_deg"),
                z_m=(s["worst"] or {}).get("z_m"),
                first_optical=s["first_optical"],
                first_temperature=s["first_temperature"],
            )
            rows.append(row)
    required = [r for r in rows if r["primary"]]
    valid = all(r["valid"] for r in required)
    physical = valid and all(r["thermal_optical"] for r in required)
    incomplete = any(r["truncated"] for r in required)
    possible = physical and not incomplete
    execution_ok = not (stats["missing"] or stats["rejected"] or stats["pending"])
    first = min((r for r in required if r["first"] is not None), key=lambda r: r["first"], default=None)
    peak = max(required, key=lambda r: max(r["peak_a"], r["peak_b"]))
    min_gap = min((r for r in required if r["min_left"] is not None), key=lambda r: r["min_left"], default={})
    remark = []
    if not valid:
        remark.append("限值出域")
    if first is not None:
        remark.append(first["first_constraint"] or "物理约束")
    if incomplete:
        remark.append("窗口未恢复")
    if stats["pending"]:
        remark.append("窗口末仍有在途批次或回执")
    if stats["rejected"]:
        remark.append("镜面拒动")
    if stats["missing"]:
        remark.append("缺回执")
    stats.update(
        branch=branch,
        passed=bool(possible and execution_ok),
        valid=bool(valid),
        physics=bool(physical),
        complete=not incomplete,
        execution_ok=bool(execution_ok),
        reason="、".join(remark),
        heat=rows[0]["energy"],
        min_online=rows[0]["min_online"],
        mean_online=rows[0]["mean_online"],
        peak=max(peak["peak_a"], peak["peak_b"]),
        peak_inventory=peak["kg"],
        peak_dt=peak["dt"],
        worst_gap=min_gap.get("min_left"),
        tight=min_gap.get("panel"),
        worst_dt=min_gap.get("dt"),
        worst_inventory=min_gap.get("kg"),
        samples=len(required),
        all_inventory=all(r["thermal_optical"] and not r["truncated"] for r in rows),
        first=first["first"] if first else None,
        first_constraint=first["first_constraint"] if first else None,
        first_inventory=first["kg"] if first else None,
        first_dt=first["dt"] if first else None,
    )
    return stats, jobs, rows


def run_trial(parent, scene, parameters, notify=lambda _: None):
    cfg = settings(parameters)
    failed = blocked(scene, cfg)
    cases = {}
    samples = []
    jobs = []
    for track in TRACKS:
        info, packets, results = replay_track(parent, scene, track, cfg, failed, notify)
        cases[track] = info
        samples.extend(results)
        jobs.extend(dict(branch=track, **pkt) for pkt in packets)
    comparable = all(cases[k]["passed"] for k in ("aps", "conservative"))
    return dict(
        params=cfg,
        branches=cases,
        comparison_allowed=comparable,
        gain_mwh=cases["aps"]["heat"] - cases["conservative"]["heat"] if comparable else None,
        fault_kks=[scene.data["kks"][i] for i in failed],
        guard=parent.cfg["guard_inventory"],
        inventory=parent.cfg["inventory"],
        original_dt=parent.cfg["dt"],
        packets=jobs,
        samples=samples,
    )


def public_packets(result):
    return [{k: v for k, v in r.items() if k not in ("members", "denied")} for r in result["packets"]]


def save_result(scene, result, identifier, elapsed):
    out = OUT / "execution" / safe_id(scene.data["id"]) / safe_id(identifier)
    out.mkdir(exist_ok=False, parents=True)
    tag = dict(trial=identifier, run=scene.data["id"], scene_sha=scene.signature, notice=NOTE)
    for name, rows in [
        ("samples", result["samples"]),
        ("packets", public_packets(result)),
        ("branches", result["branches"].values()),
    ]:
        csv_out(out / (name + ".csv"), [dict(**tag, **row) for row in rows] or [dict(**tag, empty=True)])
    write_members(out, scene, tag, result["packets"])
    return finish_result(out, tag, result, elapsed)


def write_members(out, scene, tag, packets):
    # Keep KKS and every effective batch. An unconfirmed movement is not
    # treated as absent and a rejected mirror cannot vanish from the flux.
    with gzip.open(out / "members.csv.gz", "wt", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                *tag,
                "branch",
                "packet",
                "command",
                "kks",
                "request_s",
                "scheduled_s",
                "due_s",
                "effective_s",
                "ack_s",
                "status",
            ]
        )
        for p in packets:
            denied = set(p["denied"])
            for index in p["members"]:
                completed = p["due"] <= scene.data["end"]
                state = (
                    "pending"
                    if not completed
                    else "refused"
                    if index in denied
                    else "unconfirmed"
                    if p["ack"] is None
                    else "effective"
                )
                writer.writerow(
                    [
                        *tag.values(),
                        p["branch"],
                        p["packet"],
                        p["command"],
                        scene.data["kks"][index],
                        p["request"],
                        p["scheduled"],
                        p["due"],
                        p["effective"] if completed and index not in denied else None,
                        p["ack"],
                        state,
                    ]
                )


def finish_result(out, tag, result, elapsed):
    data = clean(
        dict(
            **tag,
            **{k: v for k, v in result.items() if k != "packets"},
            packets=public_packets(result),
            order=ORDER,
            version=VERSION,
            source=source_hash(),
            elapsed=elapsed,
            files={p.name: sha(p) for p in out.iterdir()},
        )
    )
    data["seal"] = digest(data)
    write(out / "result.tmp", data)
    os.replace(out / "result.tmp", out / "result.json")
    return data


def prepare_scene(run, expected=None, notify=lambda _: None):
    scene = load_scene(folder_for(run), run, expected)
    if scene.data["version"] != VERSION or scene.data["origin"] != "V4":
        raise ValueError("分批执行只支持同版 V4 事件")
    if "pacing" in scene.data or "motion" in scene.data:
        raise ValueError("派生回放已包含分批或运动记录，请选择原始 V4 事件试算")
    parent, _ = reconstruct(scene, notify)
    return scene, parent


def evaluate(run, options, notify=print, *, expected=None, identifier=None):
    before = time.perf_counter()
    cfg = settings(options)
    scene, parent = prepare_scene(run, expected, notify)
    value = run_trial(parent, scene, cfg, notify)
    return save_result(scene, value, identifier or new_id("EXEC"), time.perf_counter() - before)


def load_result(run, sig, identifier):
    out = OUT / "execution" / safe_id(run) / safe_id(identifier)
    data = read(out / "result.json")
    seal = data.pop("seal")
    if (
        data["run"] != run
        or data["trial"] != identifier
        or data["scene_sha"] != sig
        or data["version"] != VERSION
        or digest(data) != seal
    ):
        raise ValueError("分批试算与原归档不匹配")
    expected = {"samples.csv", "packets.csv", "members.csv.gz", "branches.csv"}
    if set(data["files"]) != expected or any(sha(out / name) != data["files"][name] for name in expected):
        raise ValueError("分批执行明细校验失败")
    return dict(data, seal=seal)


def available(run, sig, limit=40, *, trial_ids=None, focus=None, pace_ids=None):
    """Optional pump sensitivity is a separate, hash-bound study of the issued APS actions."""
    root = OUT / "execution" / safe_id(run)
    if trial_ids is None:
        trial_ids = [p.parent.name for p in sorted(root.glob("*/result.json"), reverse=True)[:limit]]
        # A shared link can refer to an earlier record beyond the history page.
        if focus and focus not in trial_ids:
            trial_ids.append(safe_id(focus))
    if pace_ids is not None and not set(pace_ids).issubset(trial_ids):
        raise ValueError("重排试验未对应本次分批镜单")
    data = [load_result(run, sig, identifier) for identifier in trial_ids]
    study = root / "sensitivity.json"
    if study.exists():
        extra = read(study)
        seal = extra.pop("seal")
        if digest(extra) != seal or extra["run"] != run or extra["scene_sha"] != sig:
            raise ValueError("泵刷新时钟附表与该事件不匹配")
        for row in data:
            if row["trial"] not in extra["trials"]:
                continue
            item = extra["trials"][row["trial"]]
            if item["reference"] != row["seal"]:
                raise ValueError("泵刷新时钟附表的分批镜单已变化")
            row["pump_study"] = dict(item, study_sha=seal)
    if (OUT / "pacing" / safe_id(run)).is_dir():
        from .paced import load_paced

        links = {}
        for manifest in sorted((OUT/"runs").glob("V4P-*/manifest.json")):
            item=read(manifest)
            p=item.get("pacing")
            if (not p or item.get("version")!=VERSION or item["id"]!=manifest.parent.name
                or p["source"]!=run or p["source_sha"]!=sig):
                continue
            links[(p["trial_sha"],p["pace_sha"])]=dict(id=item["id"],sha=item["files"]["scene.json"])
        for row in data:
            if pace_ids is not None and row["trial"] not in pace_ids and not focus:
                continue
            value = load_paced(row, (pace_ids or {}).get(row["trial"]))
            if value is not None:
                row["paced"] = value
                row["timeline"] = links.get((row["seal"],value["seal"]))
    if pace_ids and any(r["trial"] in pace_ids and "paced" not in r for r in data):
        raise ValueError("所选重排试验缺失")
    return data
