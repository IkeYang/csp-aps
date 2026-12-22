"""Explicit case catalog, separate from the live source and runtime journal."""

from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
from threading import Lock

import numpy as np

from .assets import manifest as asset_manifest, location_digest
from ..hami import SALT_INLET_C, SALT_OUTLET_DESIGN_C
from .dense import archived_dense
from ..hami_v4.exchange import decoded, encoded, load_scene
from ..hami_v4.spec import OUT as V4_OUT, ROOT, normalize, read
from ..hami_v4.movie import films as v4_films
from . import NOTICE, afd, examples
from .limits import grid_review
from .ground import distribution, thumbnail
from .terrain import terrain_view

SAMPLE = os.getenv("HAMI_V5_SYNTHETIC")
LESSONS = Path(SAMPLE)/"lessons.json" if SAMPLE else ROOT / "cases/hami_v5/lessons.json"
DETAILS = ROOT / "results/hami_v4/delivery/report.md"
BRANCHES = {"aps": "动态 APS", "hold": "保持原镜单", "conservative": "模拟保守撤镜", "fixed": "固定动作对照"}
NEXT = [
    ("局部镜组故障", "故障隔离和镜单重新分配"),
    ("单路流量下降", "核对两路负荷及出口温度"),
    ("大范围移动云影", "多扇区联合调度"),
    ("换单遇到检修镜", "计划镜单与可用镜不一致"),
    ("数据断流与恢复", "恢复后按新快照研判"),
    ("完整多云运行日", "全天可行性与累计吸收热量"),
]
_READ = Lock()
ARCHIVE_GEOMETRY_KEYS = ("xyz", "ids", "kks", "sectors", "available", "terrain", "receiver", "grid",
                         "check", "panels", "paths")


@lru_cache(maxsize=1)
def lessons():
    courses = read(LESSONS) if LESSONS.is_file() else []
    return {d["id"]: d for d in courses}


def index(jobs=()):
    trials = [dict(id=x["id"], run=x["id"], title=x["title"], parent=x["parent"],
                   updated=x["updated"], passed=x.get("passed"), modifier=x["modifier"])
              for x in jobs if x["state"] == "complete" and afd.TRIAL.fullmatch(x["id"])]
    return dict(dataset="synthetic" if SAMPLE else "candidate", cases=list(lessons().values()), trials=trials, examples=examples.catalog(),
                planned=[dict(number=i, title=a, question=b, verified=False) for i, (a, b) in enumerate(NEXT, 10)],
                notice=NOTICE)


@lru_cache(maxsize=2)
def _load(run, root=None):
    if run in examples.PREBUILT:
        return load_scene(examples.path(run), run, examples.manifest(run)["files"]["scene.json"])
    path = afd.run_path(root, run) if root else V4_OUT / "runs" / run
    return load_scene(path, run)


def scene(case_id, trials=None):
    if case_id in examples.IDS:
        with _READ:
            return _load(case_id)
    if isinstance(case_id, str) and afd.TRIAL.fullmatch(case_id):
        afd.record(trials, case_id)
        with _READ:
            return _load(case_id, trials)
    course = lessons().get(case_id)
    if not course or not course.get("run"):
        raise ValueError("这个案例没有已封存的三维时间轴")
    with _READ:
        return _load(course["run"])


def find_run(run):
    if run not in {row.get("run") for row in lessons().values()}:
        raise ValueError("只能选择已核验的案例归档")
    with _READ:
        return _load(run)


def schema_for(model):
    data = model.data
    geom = {key: data[key] for key in ARCHIVE_GEOMETRY_KEYS}
    return dict(**geom, assets=asset_manifest(), locationSha=location_digest(data["ids"],model.xyz),
                dataset="synthetic" if SAMPLE else "candidate",
                optics=data["cfg"].get("optics","legacy"), id=model.signature, layoutId=model.signature, mirrorCount=len(data["kks"]), farTerrain=terrain_view(),
                sectorNames=data["panels"], simulationDate=data["cfg"]["time"][:10])


def info(case_id, trials=None):
    trial = afd.TRIAL.fullmatch(case_id)
    course = afd.record(trials, case_id) if trial else lessons().get(case_id)
    example = case_id in examples.IDS
    if example:
        course = examples.item(case_id)
    if course is None:
        raise ValueError("案例编号无效")
    if not trial and "run" not in course:
        return document_evidence(case_id)
    archive = scene(case_id, trials)
    b = archive.data
    frames = b["branches"]
    lesson = afd.lesson(archive, course["parent"]) if trial else None
    source = "独立试算 · 模拟限值" if trial else "V4 封存仿真"
    if b["id"] == examples.EARLY:
        source = "V4 六秒早散试验 · V5 同镜单复算"
    if SAMPLE:
        source = "合成示例 · 无现场数据"
        lesson = course if not trial else lesson
    if example:
        source = "常见工况 · 封存仿真"
        lesson = dict(afd.lesson(archive, "B"), title=course["title"], source=source, type="常见工况",
                      question=course["weatherNote"] if case_id in examples.WEATHER else course["note"])
    return dict(case=case_id, run=b["id"], sha=archive.signature, start=b["start"], end=b["end"],
                source=source, intent="case", inletC=SALT_INLET_C, outletC=SALT_OUTLET_DESIGN_C, geometry=schema_for(archive), lesson=lesson,
                groundStrip=_weather_strip(archive), groundHistory=_sector_history(archive),
                afd=afd.settings(b["cfg"]), operation={k: b["cfg"][k] for k in
                    ("weather", "pump", "dni", "flow", "mode", "inventory", "delay", "early", "dt", "guard_inventory")},
                scenario=b["scenario"]["code"], scenarioId=b["scenario"]["id"],
                time=b["cfg"]["time"], duration=b["end"] - b["start"],
                branches=[dict(code=k, label=BRANCHES[k], events=_events(archive, v), **v["summary"])
                          for k, v in frames.items()],
                notices=NOTICE)


def _sector_history(archive):
    """Mean of every engineering position per sector on the observed event clock."""
    frames = archive.data["branches"]["aps"]["frames"]
    times, keep = np.unique(archive.clocks["aps"], return_index=True)
    phase = np.asarray([r["phase"] for r in frames])[keep]
    mean = np.stack([archive.unit[:, archive.sector == k].mean(axis=1) for k in range(16)])
    values = np.stack([np.interp(phase, archive.knots, row) for row in mean]) * archive.data["cfg"]["dni"]
    return dict(time=times.tolist(), sectorMean=encoded(values, "<f4"), unit="W/m²",
                names=archive.data["panels"], basis="all_positions")


def _weather_strip(archive):
    """Key weather frames on the *physical* clock, including advanced cloud edges."""
    data = archive.data
    frames = data["branches"]["aps"]["frames"]
    phase = [r["phase"] for r in frames]
    light = np.interp(phase, archive.knots, archive.unit.mean(axis=1))
    shaded = np.flatnonzero(light < 1 - 1.e-6)
    if not len(shaded):
        picks = np.linspace(0, len(frames)-1, 5, dtype=int)
    else:
        last = min(len(frames)-1, int(shaded[-1])+1)
        # Select by weather phase rather than sample count (denser during motion).
        # Include the beginning and midpoint of the actual clearing edge.
        phases = np.asarray(phase)
        def at(t):
            return int(np.argmin(np.abs(phases - t)))
        weather = data["cfg"]["weather"]
        if weather == "broken":
            peaks = [at(t) for t in (36, 96, 162)]
        else:
            peaks = [int(np.argmin(light))]
        release = {"short": 36, "break": 104, "wide": 104, "local": 96, "broken": 168}.get(weather)
        if release is None:
            release = data["cfg"]["tail"] - 60
        edge = [at(release), at((release + phases[last]) / 2)]
        events = data["branches"]["aps"]["commands"]
        if events and len(peaks) == 1:
            peaks.append(min(len(frames)-1, int(np.searchsorted(archive.clocks["aps"], events[0]["request"]))))
        picks = sorted({0, *peaks, *edge, last, len(frames)-1})
    results = []
    for index in picks:
        row = frames[index]
        if results and results[-1]["at"] == row["t"]:
            continue
        j, _ = archive._field_index(row)
        a, b = archive.knots[j:j + 2]
        u = float(np.clip((row["phase"] - a) / (b - a), 0., 1.))
        tau = archive.unit[j] + u * (archive.unit[j + 1] - archive.unit[j])
        tile = thumbnail(data["cfg"]["dni"], tau, data["clouds"][j:j + 2], u)
        results.append(dict(tile, at=row["t"]))
    return results


def _events(archive, branch):
    events = []
    for event in branch["commands"]:
        old_on, old_pose, _ = archive.controls[event["before"]]
        new_on, new_pose, _ = archive.controls[event["action"]]
        changed = (old_on != new_on) | (old_on & new_on & (old_pose != new_pose).any(axis=1))
        events.append(dict(**{k: event.get(k) for k in (
            "request", "delivered", "ack", "effective", "removed", "added", "aimed", "reason", "packet")},
            mirrors=np.flatnonzero(changed).tolist()))
    return events


def _decision(branch, sec):
    # No recommendation is invented for archives with only execution evidence.
    row = next((d for d in reversed(branch["decisions"]) if d["published"] <= sec), None)
    if row is None:
        return None
    hold = row.get("hold") or {}
    return dict(published=row["published"], end=row["end"], state=row["state"], label=row["label"],
                reason=row["reason"], first=hold.get("first"), constraint=hold.get("first_constraint"),
                panel=(hold.get("first_location") or {}).get("panel") if isinstance(
                    hold.get("first_location"), dict) else None)


def document_evidence(case_id):
    d = lessons()[case_id]
    if case_id == "ACK":
        trials = []
        run = lessons()["G"]["run"]
        for id_ in d["trials"]:
            archive = find_run(run)
            from ..hami_v4.execution import load_result
            # V4's accessor checks the seal and its connection to the scene.
            data = load_result(run, archive.signature, id_)
            if data["scene_sha"] != archive.signature:
                raise ValueError("反馈试验与镜场归档摘要不一致")
            trials.append(dict(trial=data["trial"], params=data["params"], branches=data["branches"],
                               source=data["run"], sceneSha=data["scene_sha"]))
        return dict(case=case_id, kind="evidence", source="V4 封存执行试验", trials=trials)
    if case_id == "STALE":
        results = []
        for run in d["trials"]:
            report = read(V4_OUT / "runs" / run / "failure.json")
            if report["id"] != run or report["status"] != "无法评估":
                raise ValueError("未通过算例的记录与索引不一致")
            results.append(report)
        return dict(case=case_id, kind="evidence", source="V4 封存故障记录", trials=results)
    return dict(case=case_id, kind="day", source="V4 封存的已复核日计划")


@lru_cache(maxsize=1)
def _reference():
    return read(LESSONS.with_name("reference.json"))


def _point_check(model, case_id, sec, side, row, r, power, sigma, anchor_second=None):
    """Resum the actual mirror footprints at a common dense cell across policies.

    Use the reference branch's limiting cell at the selected time, never the
    nearest coarse display pixel. M is about the in-motion minimum, so its
    continuous path is the reference rather than the unmoved mirror list.
    """
    if not row["valid"]:
        return None
    d = model.data
    base = "aps" if case_id == "M" else "hold"
    if anchor_second is not None and (not np.isfinite(anchor_second) or not d["start"] <= anchor_second <= d["end"]):
        raise ValueError("参考时刻超出此案例范围")
    anchor = model.frame(base, sec if anchor_second is None else anchor_second, side)["record"]
    point = anchor.get("tight")
    if not point or not anchor["valid"] or (anchor_second is None and anchor["t"] != row["t"]):
        return None
    ref = _reference() if not SAMPLE and LESSONS.with_name("reference.json").is_file() else {}
    if (ref and case_id in ("A", "B", "G") and anchor["t"] == ref["t"]
            and d["receiver"] == ref["receiver"] and d["panels"] == ref["panels"]):
        point = ref["position"]
        base = "B-hold"
    panel = d["panels"].index(point["panel"])
    a = np.radians(point["az_deg"])
    normal = np.array([np.sin(a), np.cos(a), 0.])
    center = normal * d["receiver"]["radius"]
    center[2] = point["z_m"]
    direction = r["aims"] - model.xyz
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    delta = center - r["aims"]
    path = np.einsum("ij,ij->i", direction, delta)
    distance2 = np.maximum(0., np.einsum("ij,ij->i", delta, delta) - path*path)
    incidence = np.maximum(0., -np.einsum("ij,j->i", direction, normal))
    inv = .5 / (sigma * sigma)
    values = np.exp(-distance2 * inv) * inv * r["mask"] * power * r["tau"] * incidence / (1000*np.pi)
    fd = float(values.sum())
    height = np.clip((point["z_m"] - d["receiver"]["bottom"]) / d["receiver"]["height"],0.,1.)
    _, scenario = normalize(d["cfg"])
    afd = float(scenario.shape(np.array([panel]), np.array([height]))[0] * row["factor"][panel])
    check = afd * d["check"]
    ids = np.argsort(-values, kind="stable")[:12]
    return dict(reference=base, at=anchor["t"], position=point, fd=fd, afd=afd, check=check,
                margin=check-fd, residual=float(values[~np.isin(np.arange(len(values)),ids)].sum()),
                contributors=[dict(i=int(i), q=float(values[i])) for i in ids if values[i] > 0.])


def frame(case_id, branch, sec, side="after", trials=None, *, anchor_second=None):
    archive = scene(case_id, trials)
    d = archive.data
    r = archive.frame(branch, sec, side)
    row = r["record"]
    control = d["controls"][str(row["action"])]
    base = d["controls"]["0"]
    size = len(d["kks"])
    p0 = decoded(base["power"])
    s0 = decoded(base["sigma"])
    if control.get("shared_pose") or row["action"] == 0:
        power, sigma = p0, s0
    else:
        power, sigma = decoded(control["power"]), decoded(control["sigma"])
        if control.get("motion_patch"):
            ix = d["motion"]["indices"]
            p0, s0 = p0.copy(), s0.copy()
            p0[ix], s0[ix] = power, sigma
            power, sigma = p0, s0
    if power.size != size or sigma.size != size:
        raise ValueError("逐镜贡献的光斑参数与镜位不一致")
    j, _ = archive._field_index(row)
    u = float(np.clip((row["phase"] - d["knots"][j]) / (d["knots"][j + 1] - d["knots"][j]), 0.0, 1.0))
    flat = r["margin"].ravel()
    low = int(np.nanargmin(flat)) if np.isfinite(flat).all() else None
    observed = dict(case=case_id, branch=branch, kind="case", layout=archive.signature, run=d["id"],
                    requestSecond=sec, at=row["t"], phase=u, side=side,
                    decision=_decision(d["branches"][branch], row["t"]),
                    point=_point_check(archive, case_id, sec, side, row, r, power, sigma, anchor_second),
                    dense=archived_dense(archive, branch, row) if case_id == "B" and not SAMPLE else None,
                    limiting=row.get("tight"), panelState=afd.panel_states(row, d["paths"]),
                    archived=dict(c={k: row.get(k) for k in ("t", "action", "flow", "demand", "delayed", "temp", "power", "mw", "fd", "ratio",
                                                             "peak", "outlet", "online", "valid", "plan",
                                                             "left", "left_panel", "check")} ))
    _, scenario = normalize(d["cfg"])
    review = grid_review(r["fd"],r["L"],scenario,d["grid"],low is not None and row["valid"])
    return dict(**observed, review=review, id=f"{d['id']}/{branch}/{row['t']}/{side}", grid=d["grid"], plan=control["plan"],
                visibility=encoded(decoded(control["visibility"]),"<f4") if control.get("visibility") else None,
                towerShadow=encoded(decoded(control["towerShadow"]),"<f4") if control.get("towerShadow") else None,
                on=encoded(r["mask"], "u1"), pose=encoded(r["pose"], "<f4"), fd=encoded(r["fd"], "<f4"),
                afd=encoded(r["L"], "<f4"), power=encoded(power, "<f4"), sigma=encoded(sigma, "<f4"),
                trans=encoded(r["tau"], "<f4"), sun=d["sun"], clouds=d["clouds"][j:j + 2],
                ground=distribution(d["cfg"]["dni"], r["tau"], d["clouds"][j:j+2],
                                    u, archive.sector, r["mask"]),
                hot=int(r["fd"].argmax()), low=low, online=int(np.count_nonzero(r["mask"])),
                minMargin=row.get("left") if row["valid"] else None,
                displayMargin=float(flat[low]) if low is not None else None, limitValid=low is not None)


def timeline(case_id, branch, cell=None, trials=None, panel=None):
    """Compact, chart-ready samples from one sealed playback branch."""
    archive = scene(case_id, trials)
    if branch not in archive.data["branches"]:
        raise ValueError("分支不存在")
    if cell is not None and (type(cell) is not int or not 0 <= cell < int(np.prod(archive.data["grid"]))):
        raise ValueError("热流网格位置无效")
    if panel is not None and (panel not in archive.data["panels"] or cell is not None):
        raise ValueError("请选择一块有效管屏或单个网格")
    if panel is not None:
        p = archive.data["panels"].index(panel)
        width = archive.data["grid"][1] // 16
        route, sequence = next((k, v) for k,v in archive.data["paths"].items() if panel in v)
        side, station = ("A", "B").index(route), sequence.index(panel)
        columns = slice(p*width, (p+1)*width)
    rows = []
    controls = archive.data["controls"]
    transmission = archive.unit.mean(axis=1)
    for frame in archive.data["branches"][branch]["frames"]:
        control_key = str(frame["action"])
        if control_key not in controls:
            raise ValueError("时间轴引用了不存在的镜单")
        temp, flow = frame["temp"], frame["flow"]
        sample = dict(t=float(frame["t"]), valid=bool(frame["valid"]),
                         margin=float(frame["left"]) if frame["valid"] else None,
                         power=float(frame["mw"]), online=int(controls[control_key]["count"]),
                         tempA=float(temp[0][-1]), tempB=float(temp[1][-1]),
                         flowA=float(flow[0]), flowB=float(flow[1]))
        # Same interpolation as Scene.at(), without per-frame mirror normals.
        j, k = archive._field_index(frame)
        t0, t1 = archive.knots[j:j+2]
        phase = min(1., max(0., (frame["phase"] - t0) / (t1 - t0)))
        fields = archive.controls[frame["action"]][2]
        sample["dni"] = float((transmission[j] + phase * (transmission[j+1] - transmission[j]))
                              * archive.data["cfg"]["dni"])
        if panel is not None:
            lower, upper = fields[k, :, columns], fields[k+1, :, columns]
            q = lower + phase * (upper - lower)
            sample["panelFD"] = float(q.max())
            sample["panelOutlet"] = float(temp[side][station]) if frame["valid"] else None
            sample["trainOutlet"] = float(temp[side][-1]) if frame["valid"] else None
            sample["panelMargin"] = float((archive.shape[:, columns] * frame["factor"][p]
                                            * archive.data["check"] - q).min()) if frame["valid"] else None
        if cell is not None:
            q0, q1 = fields[k].flat[cell], fields[k+1].flat[cell]
            sample["spotFD"] = float(q0 + phase * (q1 - q0))
            p = int(archive.panels.flat[cell])
            limit = float(archive.shape.flat[cell] * frame["factor"][p]) if frame["valid"] else None
            sample["spotAFD"] = limit
            sample["spotLimit"] = limit * archive.data["check"] if limit is not None else None
        rows.append(sample)
    return dict(case=case_id, branch=branch, cell=cell, panel=panel, start=archive.data["start"], end=archive.data["end"], rows=rows)


def case_films():
    output = []
    for row in lessons().values():
        run = row.get("run")
        if run and run not in examples.PREBUILT:
            for f in v4_films(run):
                if f.get("status") == "完成":
                    ident = f["id"]
                    if "engineering.mp4" not in f.get("files", {}):
                        continue
                    output.append(dict(case=row["id"], title=row["title"], run=run, id=ident, cfg=f))
    return output
