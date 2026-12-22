"""AFD design sweeps. Freeze the event once, keep a separate replay for each scenario."""

from __future__ import annotations

import os
import time
from datetime import datetime

import numpy as np

from ..hami import SALT_OUTLET_DESIGN_C, salt_temperatures
from ..hami_v3.afd import ALL, BOOK, finite, resolve
from ..hami_v3.common import csv_out, heat, incident, key, sha
from ..hami_v3.static import verify
from .archive import folder_for, new_id, run, safe_id
from .exchange import load_scene
from .plans import Plan, beams, static_snapshot
from .refine import check, reviewed
from .resources import ensure_capacity
from .spec import (
    NOTE,
    OUT,
    VERSION,
    clean,
    digest,
    normalize,
    raw,
    read,
    source_hash,
    write,
)


def preview(request):
    """Use exactly the solver's surface coordinates, table interpolation and state domain."""
    cfg, sc = normalize(request["cfg"])
    panel = request.get("panel", sc.panels[0])
    if panel not in ALL:
        raise ValueError("未知预览管屏")
    p = ALL.index(panel)
    u = finite(request.get("u", 0.5), "相对高度", 0, 1)
    temp = flow = None
    local = panel in sc.panels
    state = request.get("state")
    if state is not None and local and sc.modifier != "off_fixed":
        if not isinstance(state, dict) or set(state) != {"temperature", "flow"}:
            raise ValueError("请同时指定管屏均温及分路流量")
        temp = finite(state["temperature"], "预览盐温")
        flow = finite(state["flow"], "预览流量")
    curve = sc.summary(p, temp, flow)
    base = sc.summary(p)
    factor = 1.0 if temp is None else float(sc.correction(temp, flow)[p])
    limit = float(sc.shape(p, u)) * factor
    curves = {}
    if sc.cfg["source"] == "synthetic" and local:
        # Never scale an absolute CSV or pretend the unchanged background is the selected panel.
        for k in BOOK["severity"]:
            curves[k] = resolve(dict(sc.cfg, severity=k)).summary(p, temp, flow)["L"]
        for k in BOOK["profiles"]:
            curves[k] = resolve(dict(sc.cfg, profile=k)).summary(p, temp, flow)["L"]
    return dict(
        scenario=sc.info,
        config_digest=digest(cfg),
        panel=panel,
        local=local,
        state=None if temp is None else state,
        factor=factor,
        curve=curve,
        base=base,
        curves=curves,
        work=sc.work,
        check=sc.check,
        sample=dict(u=u, limit=limit, check=limit * sc.check, work=limit * sc.work),
    )


def fixed_plan(cfg, sc, reference):
    """Recheck the original KKS, on/off states and two-axis endpoints under the new AFD.

    Do not silently drop mirrors that already violate the test limit at t=0.
    """
    tic = time.perf_counter()
    if not isinstance(reference, dict) or set(reference) != {"id", "sha"} or not reference["sha"]:
        raise ValueError("旧镜单复核需要已封存的运行编号及摘要")
    run_id = safe_id(reference["id"])
    scene = load_scene(folder_for(run_id), run_id, reference["sha"])
    d = scene.data
    s = static_snapshot(cfg)
    if d["origin"] != "V4" or d["version"] != VERSION or not d["static"]:
        raise ValueError("只支持同版本 V4 归档的晴空起点")
    if (
        s.signature != d["input_id"]
        or not np.array_equal(d["kks"], s.kks)
        or not np.array_equal(scene.available, s.available)
        or not np.array_equal(scene.xyz, s.model.field.xyz)
        or any(cfg[k] != d["cfg"][k] for k in ("time", "dni", "mode", "flow", "unavailable"))
    ):
        raise ValueError("旧镜单的时刻、DNI、可用镜、瞄准模式或分路流量已变化")
    on, pose, _ = scene.controls[0]
    plan_id = key(pose, on)
    if plan_id != d["static"]["plan_id"] or plan_id != d["controls"]["0"]["plan"]:
        raise ValueError("旧镜单的目标或投入状态不符")
    beam = beams(s, pose, on=on)
    flow = np.asarray(cfg["flow"], float)
    power = heat(incident(beam, s.grids[0], on), s.grids[0])
    temp = salt_temperatures(power, flow)
    checks, fields = verify(s, sc, beam, on, temp, flow)
    if not np.isclose(power.sum(), d["static"]["power_mw"], rtol=0, atol=1.0e-6):
        raise ValueError("旧镜单的晴空功率无法复现")
    meta = dict(
        token=digest([s.signature, sc.id, plan_id, reference]),
        plan_id=plan_id,
        input_id=s.signature,
        scenario_id=sc.id,
        method="固定旧镜单复核",
        fixed_from=reference,
        fixed_scenario=d["scenario"]["id"],
        mode=cfg["mode"],
        flow=flow,
        time=cfg["time"],
        dni=cfg["dni"],
        online=int(on.sum()),
        e1=int((on & (s.sector == 0)).sum()),
        heights=np.unique(pose[on & (s.sector == 0), 1]),
        power_mw=power.sum(),
        steady=temp,
        checks=checks,
        elapsed_s=time.perf_counter() - tic,
        notice=NOTE,
    )
    return Plan(s, sc, pose, on, flow, temp, [r[0] for r in fields], meta)


def scenarios(request):
    cfg = request.get("cfg")
    if not isinstance(cfg, dict) or set(request) - {"cfg", "profiles", "reference"}:
        raise ValueError("请指定一组共同事件输入")
    profiles = request.get("profiles")
    if not isinstance(profiles, list) or not 1 <= len(profiles) <= 25:
        raise ValueError("每批请选择 1 至 25 条 AFD 曲线")
    if cfg.get("source", "synthetic") != "synthetic":
        raise ValueError("批量档位对照仅支持模拟预设，请先切换限值来源")
    return profiles


def candidate(cfg, item):
    if not isinstance(item, dict) or "scenario" not in item or set(item) - {"scenario", "beta"}:
        raise ValueError("仅允许逐项改变 AFD 档位、形状和幅度")
    return dict(cfg, **item)


def evaluate(cfg, reference, run_id, notify):
    cfg, sc = normalize(cfg)
    if reference is not None:
        notify("核对原镜单、三种网格与两路稳态")
        plan = fixed_plan(cfg, sc, reference)
    else:
        plan = None
    run(cfg, notify, identifier=run_id, reference=plan)
    root = folder_for(run_id)
    meta = read(root / "manifest.json")
    sig = meta["files"]["scene.json"]
    if meta["scenario_id"] != sc.id or meta["config_digest"] != digest(cfg):
        raise ValueError("归档场景与批次输入不匹配")
    check(run_id, notify, expected=sig)
    report = reviewed(meta)
    scene = load_scene(root, run_id, sig)
    static = scene.data["static"]
    tests = static["checks"]
    tight = min(tests, key=lambda x: x["left"])
    w = meta["summary"]["aps"]
    row = next(r for r in report["outcomes"] if r["branch"] == "aps")
    worst = w.get("worst") or {}
    static_pass = (
        all(v["check_pass"] for v in tests)
        and np.max(np.array(static["steady"])[:, -1]) <= SALT_OUTLET_DESIGN_C
    )
    failed = [
        r
        for r in report["records"]
        if r["branch"] == "aps" and (r["nominal"] or report["guard"]) and not r["passed"]
    ]
    reason = "、".join(map(str, w["reasons"]))
    if not reason and failed:
        reason = "加密复核 · " + str(
            failed[0]["first_constraint"] or ("窗口截断" if failed[0]["truncated"] else "状态无效")
        )
    if not static_pass:
        reason = "静态镜单超限" + (" · " + reason if reason else "")
    return dict(
        scenario_id=sc.id,
        config_digest=meta["config_digest"],
        source_hash=meta["source_hash"],
        input_id=meta["input_id"],
        plan_id=static["plan_id"],
        static_pass=bool(static_pass),
        static_mw=static["power_mw"],
        static_online=static["online"],
        static_left=tight["left"],
        static_panel=tight["left_panel"],
        static_grid=tight["grid"],
        static_e1=static["e1"],
        levels=[c["limits_id"] for c in tests],
        static_heights=static["heights"],
        hold_passed=report["stats"]["hold"]["passed"],
        holds_mwh=meta["summary"]["hold"]["energy"],
        original_step_s=cfg["dt"],
        event_aps_mwh=w["energy"],
        event_peak_a=w["peak_a"],
        event_peak_b=w["peak_b"],
        added=w["added"],
        removed=w["removed"],
        aimed=w["aimed"],
        max_afd=w["max_afd"],
        tight_s=w["tight_s"],
        tight_panel=worst.get("panel"),
        tight_z=worst.get("z_m"),
        tight_az=worst.get("az_deg"),
        tight_grid=worst.get("grid"),
        first=w["first"],
        first_constraint=w["first_constraint"],
        reason=reason,
        **{
            k: row[k]
            for k in (
                "min_online",
                "changes",
                "min_dt_s",
                "required_cases",
                "failed_cases",
                "peak_c",
                "min_left_kw_m2",
                "original_passed",
                "all_inventories",
                "scene_sha",
                "refinement_seal",
            )
        },
        passed=bool(row["passed"] and static_pass),
        valid=w["valid"],
    )


def publish(path, state):
    data = clean(state)
    data["seal"] = digest(data)
    write(path / "result.tmp", data)
    os.replace(path / "result.tmp", path / "result.json")
    return data


def load_batch(identifier):
    root = OUT / "batches" / safe_id(identifier)
    data = read(root / "result.json")
    seal = data.pop("seal")
    if data["id"] != identifier or digest(data) != seal or data["version"] != VERSION:
        raise ValueError("批次配置或结果摘要不一致")
    if data.get("complete") and sha(root / "afd_comparison.csv") != data["comparison_sha"]:
        raise ValueError("批次对照表摘要不一致")
    return dict(data, seal=seal)


def perform(request, notify=print, *, identifier=None):
    """One bounded worker, atomic checkpoints and no substitutions for failed scenarios."""
    items = scenarios(request)
    identifier = safe_id(identifier or new_id("BATCH"))
    root = OUT / "batches" / identifier
    root.mkdir(exist_ok=False, parents=True)
    reference = request.get("reference")
    mode = "fixed_old" if reference is not None else "recompute_static"
    state = dict(
        id=identifier,
        version=VERSION,
        created=datetime.now().astimezone().isoformat(),
        request=request,
        method=mode,
        total=len(items),
        complete=False,
        rows=[],
        notice=NOTE,
        source_hash=source_hash(),
    )
    publish(root, state)
    for i, item in enumerate(items, 1):
        tic = time.perf_counter()
        run_id = new_id()
        name = item.get("scenario", "") if isinstance(item, dict) else ""
        row = dict(
            batch=identifier,
            run_id=run_id,
            position=i,
            method=mode,
            scenario=name,
            reference=reference.get("id") if isinstance(reference, dict) else None,
            notice=NOTE,
        )

        def progress(message):
            notify(f"{i} / {len(items)} · {name} · {message}")

        progress("核对本项配置")
        try:
            ensure_capacity(root, 2)
            cfg = candidate(request["cfg"], item)
            cfg, sc = normalize(cfg)
            row.update(
                beta=cfg["beta"],
                scope=cfg["scope"],
                modifier=cfg["modifier"],
                background=cfg["background"],
                scenario_id=sc.id,
                source=sc.cfg["source"],
                preset_version=sc.cfg["preset_version"],
                a=cfg["a"],
                b=cfg["b"],
                time=cfg["time"],
                dni=cfg["dni"],
                weather=cfg["weather"],
                pump=cfg["pump"],
                guard=cfg["guard_inventory"],
                nominal_kg=cfg["inventory"],
                flow=cfg["flow"],
                dispatch=cfg["dispatch"],
            )
            row.update(evaluate(cfg, reference, run_id, progress), status="reviewed")
        except Exception as exc:
            # Preserve the individual failure. Never label a numerical failure as an infeasible plant.
            row.update(
                status="unassessed", reason=str(exc) or type(exc).__name__, failure_type=type(exc).__name__
            )
        row["elapsed_s"] = time.perf_counter() - tic
        state["rows"].append(row)
        publish(root, state)
    flat = [
        {k: raw(v) if isinstance(v, (list, dict)) else v for k, v in row.items()} for row in state["rows"]
    ]
    csv_out(root / "afd_comparison.csv", flat)
    state.update(complete=True, comparison_sha=sha(root / "afd_comparison.csv"))
    return publish(root, state)
