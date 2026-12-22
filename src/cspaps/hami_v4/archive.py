"""Immutable simulation artefacts. A published run has no dependency on the active UI controls."""

from __future__ import annotations

import base64
import gzip
import re
import time
import uuid
from datetime import datetime

import numpy as np
from scipy.spatial import cKDTree

from ..hami import PANEL_NAMES, SERIES_PATHS
from ..hami_v3.common import NAMES, csv_out, key, sha
from .dispatch import analyze, trace_point
from .exchange import encoded, load_scene
from .field import prepare
from .plans import beams, mirror_table, solve_plan
from .resources import ensure_capacity
from .spec import (
    HORIZON,
    NOTE,
    OUT,
    PERIOD,
    VERSION,
    digest,
    normalize,
    read,
    source_hash,
    write,
)


def new_id(prefix="V4"):
    return prefix + "-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]


def safe_id(identifier):
    if not isinstance(identifier, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{1,94}", identifier):
        raise ValueError("运行编号无效")
    return identifier


def folder_for(identifier):
    return OUT / "runs" / safe_id(identifier)


def verified(root, name):
    meta = read(root / "manifest.json")
    if meta["id"] != root.name or name not in meta["files"] or sha(root / name) != meta["files"][name]:
        raise ValueError("文件校验失败，请检查运行编号与版本")
    return root / name


def landscape(s):
    # Interpolate measured pivot elevations minus the assumed 4.62 m support.
    grid = np.linspace(-1600.0, 1600.0, 129)
    x, y = np.meshgrid(grid, grid)
    xyz = s.model.field.xyz
    dist, ids = cKDTree(xyz[:, :2]).query(np.c_[x.ravel(), y.ravel()], k=8)
    weights = 1 / np.maximum(dist, 1.0) ** 2
    terrain = (weights * (xyz[ids, 2] - 4.62)).sum(axis=1) / weights.sum(axis=1)
    terrain *= np.clip((np.hypot(x.ravel(), y.ravel()) - 60) / 80, 0, 1)
    return encoded(terrain, "<f4")


def base_scene(identifier, s, sc, cfg, knots, trans, clouds, shape, origin):
    rec = s.model.rec
    return dict(
        id=identifier,
        version=VERSION,
        notice=NOTE,
        origin=origin,
        scenario=sc.info,
        cfg=cfg,
        clock="Asia/Shanghai",
        north="近似真北 · 顺时针",
        receiver=dict(radius=rec.radius, bottom=rec.bottom, height=rec.height, absorptivity=float(s.grids[0].alpha[0])),
        grid=list(s.grids[0].shape),
        unit="incident kW/m2",
        check=sc.check,
        work=sc.work,
        sun=s.vector,
        panels=PANEL_NAMES,
        paths=SERIES_PATHS,
        xyz=encoded(s.model.field.xyz),
        ids=s.model.field.ids,
        kks=s.kks,
        sectors=encoded(s.sector, "u1"),
        available=encoded(s.available, "u1"),
        terrain=landscape(s),
        shape=encoded(shape),
        knots=knots,
        trans=encoded(trans),
        clouds=clouds,
        controls={},
        branches={},
        input_id=s.signature,
        config_digest=digest(cfg),
        remarks="模拟云图与泵响应 · 分批端点切换 · 扫掠和单管热应力未验证",
    )


def control(s, pose, on, label, reason, q):
    b = beams(s, pose, on=on)
    return dict(
        plan=key(pose, on),
        mask_id=key(on),
        label=label,
        reason=reason,
        count=int(on.sum()),
        on=encoded(on, "u1"),
        pose=encoded(pose),
        q=encoded(q),
        visibility=encoded(b.visibility.combined) if b.visibility else None,
        towerShadow=encoded(b.visibility.tower) if b.visibility else None,
        sigma=encoded(b.sigma),
        power=encoded(b.power),
    )


def pack(identifier, bank, records, obs):
    plan = bank.plan
    model = base_scene(
        identifier,
        bank.s,
        plan.sc,
        bank.cfg,
        bank.sky.knots,
        bank.sky.trans,
        bank.sky.cells,
        bank.shape0,
        "V4",
    )
    model.update(start=0, end=bank.cfg["tail"], static=plan.meta, period=PERIOD, horizon=HORIZON)
    used = {0}
    for mode, record in records.items():
        trace = record["trace"]
        used.update(map(int, trace.state))
        for d in record["decisions"]:
            for f in d["projection"] + (d["selected"]["forecast"] if d["selected"] else []):
                used.add(int(f["action"]))
        frames = []
        for i in range(len(trace.t)):
            f = trace_point(bank, trace, i)
            f.update(
                demand=obs.demand[trace.i[i]],
                delayed=obs.delayed[trace.i[i]],
                side="before" if i < len(trace.t) - 1 and trace.t[i] == trace.t[i + 1] else "after",
            )
            frames.append(f)
        model["branches"][mode] = dict(
            id=identifier,
            branch=mode,
            summary=record["summary"],
            commands=record["commands"],
            decisions=record["decisions"],
            frames=frames,
            inventory=record["inventory"],
        )
    for i in sorted(used):
        a = bank.actions[i]
        model["controls"][str(i)] = control(bank.s, a.pose, a.on, a.label, a.reason, bank.display[i])
    return model


def tables(root, model, bank, records):
    sid = model["scenario"]["id"]
    identity = dict(run_id=model["id"], scenario_id=sid, notice=NOTE)
    s = bank.s
    mirror_table(bank.plan, root)
    csv_out(root / "comparison.csv", [{**identity, **r["summary"]} for r in records.values()])
    csv_out(
        root / "inventory.csv",
        [{**identity, "branch": k, **v} for k, r in records.items() for v in r["inventory"]],
    )
    timelines, choices, trials, changes = [], [], [], []
    for name, b in model["branches"].items():
        ids = {**identity, "branch": name}
        for f in b["frames"]:
            op = bank.actions[f["action"]]
            pos = f["tight"] or {}
            timelines.append(
                dict(
                    **ids,
                    t=f["t"],
                    side=f["side"],
                    action=op.label,
                    plan=op.plan,
                    count=int(op.on.sum()),
                    power_mw=f["mw"],
                    peak_fd=f["fd"],
                    max_afd=f["ratio"],
                    min_check=f["left"],
                    min_raw=f["raw"],
                    min_work=f["work_left"],
                    tight_fd=f["spot_q"],
                    tight_afd=f["spot_l"],
                    flow_A=f["flow"][0],
                    flow_B=f["flow"][1],
                    target_A=f["demand"][0],
                    target_B=f["demand"][1],
                    delayed_A=f["delayed"][0],
                    delayed_B=f["delayed"][1],
                    valid=f["valid"],
                    **pos,
                    **{
                        panel + "_out_c": f["temp"][j][k]
                        for j, path in enumerate(SERIES_PATHS.values())
                        for k, panel in enumerate(path)
                    },
                )
            )
        for d in b["decisions"]:
            sel = d["selected"] or {}
            choices.append(
                dict(
                    **ids,
                    issue_s=d["issue"],
                    horizon_s=d["end"] - d["issue"],
                    status=d["label"],
                    why=d["reason"],
                    inflight=d["inflight"],
                    forecast_crossing=d["hold"]["first"],
                    first_limit=d["hold"]["first_constraint"],
                    min_left=d["hold"]["min_left"],
                    expected_energy=d["hold"]["energy"],
                    considered=d["considered"],
                    proposal=sel.get("label"),
                    proposed_s=sel.get("when"),
                    expected_effect=sel.get("effective"),
                    cpu_wall_s=d["elapsed"],
                    instant_remove_e1_pass=(d.get("capability") or {}).get("passed"),
                    instant_remove_e1_min_left=(d.get("capability") or {}).get("min_left"),
                )
            )
        for row in records[name]["trials"]:
            trials.append({**ids, **row})
        for evt in b["commands"]:
            old, new = (bank.actions[evt[k]] for k in ("before", "action"))
            change = (old.on != new.on) | (old.on & new.on & (old.pose != new.pose).any(axis=1))
            for i in np.flatnonzero(change):
                changes.append(
                    dict(
                        **ids,
                        kks=s.kks[i],
                        id=s.model.field.ids[i],
                        sector=NAMES[s.sector[i]],
                        request_s=evt["request"],
                        verify_end=evt["verify_end"],
                        delivered_s=evt["delivered"],
                        effective_s=evt["effective"],
                        ack_s=evt["ack"],
                        state="生效" if evt["effective"] <= model["end"] else "窗口内未生效",
                        old_on=old.on[i],
                        new_on=new.on[i],
                        before_z=old.pose[i, 1],
                        after_z=new.pose[i, 1],
                        after_az=new.pose[i, 0],
                        action=evt["label"],
                        why=evt["reason"],
                    )
                )
    csv_out(root / "timeline.csv", timelines)
    csv_out(root / "decisions.csv", choices)
    if trials:
        csv_out(root / "candidates.csv", trials)
    if changes:
        csv_out(root / "actions.csv", changes)
    else:
        (root / "actions.csv").write_text(
            "run_id,scenario_id,branch,kks,id,sector,request_s,effective_s,state\n", encoding="utf-8-sig"
        )


def publish(root, model, tic, *, before_publish=None):
    ensure_capacity(root, 1.0)
    write(root / "scene.json", model)
    sig = sha(root / "scene.json")
    with (
        (root / "scene.json").open("rb") as src,
        gzip.open(root / "scene.json.gz", "wb", compresslevel=3) as out,
    ):
        while chunk := src.read(1024 * 1024):
            out.write(chunk)
    metadata = dict(
        id=model["id"],
        scenario_id=model["scenario"]["id"],
        code=model["scenario"]["code"],
        input_id=model["input_id"],
        config_digest=model["config_digest"],
        version=VERSION,
        source_hash=source_hash(),
        created=datetime.now().astimezone().isoformat(),
        scenario=model["scenario"],
        cfg=model["cfg"],
        notice=NOTE,
        origin=model["origin"],
        case=model.get("case"),
        start=model["start"],
        end=model["end"],
        elapsed=time.perf_counter() - tic,
        summary={m: r["summary"] for m, r in model["branches"].items()},
    )
    if model.get("static") and model["static"].get("fixed_from"):
        metadata["fixed_from"] = model["static"]["fixed_from"]
    if "pacing" in model:
        metadata["pacing"]=model["pacing"]
    if "motion" in model:
        metadata["motion"]=model["motion"]
    files = {
        p.name: sha(p)
        for p in root.iterdir()
        if p.is_file() and p.suffix not in (".log", ".tmp") and p.name != "manifest.json"
    }
    write(root / "manifest.tmp", dict(**metadata, files=files))
    try:
        # Exercise the very same NumPy reader as Blender before advertising an ID.
        scene = load_scene(root, model["id"], sig, pending=True)
        for label in scene.clocks:
            for t in (scene.clocks[label][0], scene.clocks[label][-1]):
                f = scene.frame(label, t)
                if f["record"]["valid"] and not np.isfinite(f["L"]).all():
                    raise ValueError("有效标识与限值不匹配")
        if before_publish is not None:
            before_publish(scene)
    except Exception:
        (root / "manifest.tmp").replace(root / "invalid.json")
        raise
    (root / "manifest.tmp").replace(root / "manifest.json")
    return metadata


def run(request, notify=print, *, identifier=None, name=None, reference=None, frozen=None):
    tic = time.perf_counter()
    identifier = safe_id(identifier or new_id())
    root = folder_for(identifier)
    root.mkdir(exist_ok=False, parents=True)
    try:
        cfg, sc = normalize(request)
        submitted = dict(id=identifier, cfg=cfg, scenario=sc.info, case=name, notice=NOTE)
        if reference is not None and reference.meta.get("fixed_from"):
            submitted["fixed_from"] = reference.meta["fixed_from"]
        write(root / "input.json", submitted)
        plan = reference or solve_plan(cfg, sc, notify)
        if (
            plan.sc.id != sc.id
            or plan.s.start.isoformat() != cfg["time"]
            or plan.s.dni != cfg["dni"]
            or not np.array_equal(plan.flows, cfg["flow"])
        ):
            raise ValueError("基准点与当前计算输入不一致")
        bank = prepare(plan, cfg, notify)
        records, obs = analyze(bank, notify, frozen=frozen)
        notify("封存共同初态、预测与执行时间轴")
        model = pack(identifier, bank, records, obs)
        model["case"] = name
        tables(root, model, bank, records)
        return publish(root, model, tic)
    except Exception as exc:
        write(
            root / "failure.json",
            dict(
                id=identifier,
                reason=str(exc),
                kind=type(exc).__name__,
                status="无法评估",
                elapsed=time.perf_counter() - tic,
                notice=NOTE,
            ),
        )
        raise


def standalone(root, *, trial_ids=None, pace_ids=None):
    """Self-contained, fully interactive replay. No fetches or external libraries."""
    from .execution import available
    from .refine import reviewed
    from .server import document

    meta = read(root / "manifest.json")
    sig = meta["files"]["scene.json"]
    payload = base64.b64encode(verified(root, "scene.json.gz").read_bytes()).decode()
    trials = available(root.name, sig, trial_ids=trial_ids, pace_ids=pace_ids)
    return document(dict(id=root.name, sha=sig, compressed=payload, refinement=reviewed(meta), trials=trials))
