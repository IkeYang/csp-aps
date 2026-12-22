"""One local operating day. Generate independently audited 15-minute references and interstitial checks."""

from __future__ import annotations

import multiprocessing as mp
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import numpy as np
import pandas as pd

from .. import sun
from ..hami import salt_temperatures
from ..hami_v3.common import NOTE, csv_out, heat, incident, key, sha
from ..hami_v3.static import verify
from .plans import Plan, beams, solve_plan, static_snapshot
from .resources import ensure_capacity, limit, workers
from .spec import OUT, VERSION, digest, normalize, read, write


def point(payload):
    options, level = payload
    cfg, sc = normalize(options)
    p = solve_plan(cfg, sc)
    return dict(
        time=cfg["time"],
        dni=cfg["dni"],
        level=level,
        token=p.meta["token"],
        scenario=sc.code,
        scenario_id=sc.id,
        plan_id=p.code,
        online=int(p.on.sum()),
        power_mw=p.meta["power_mw"],
        min_left=min(c["left"] for c in p.meta["checks"]),
        panel=min(p.meta["checks"], key=lambda c: c["left"])["left_panel"],
        peak_a=p.temp[0, -1],
        peak_b=p.temp[1, -1],
        e1=p.meta["e1"],
        e1_heights="|".join(f"{h:.6f}" for h in p.meta["heights"]),
        passed=True,
        notice=NOTE,
    )


def apply_schedule(cfg, sc, prev):
    s = static_snapshot(cfg)
    token = prev.get("applied", prev["token"])
    root = OUT / "plans" / token
    info = read(root / "plan.json")
    if (
        info["token"] != token
        or info["scenario_id"] != sc.id
        or sha(root / "plan.npz") != info["payload_sha256"]
        or info["mode"] != cfg["mode"]
        or info["flow"] != cfg["flow"]
    ):
        raise ValueError("点间镜单与限值版本不匹配")
    with np.load(root / "plan.npz") as v:
        on, pose = v["on"], v["pose"]
    if key(pose, on) != prev["plan_id"]:
        raise ValueError("实际镜单与计划点不匹配")
    b = beams(s, pose, on=on)
    q = incident(b, s.grids[0], on)
    load = heat(q, s.grids[0])
    temp = salt_temperatures(load, cfg["flow"])
    checks, fields = verify(s, sc, b, on, temp, cfg["flow"])
    info.update(
        time=cfg["time"],
        dni=cfg["dni"],
        input_id=s.signature,
        checks=checks,
        steady=temp,
        power_mw=load.sum(),
    )
    return Plan(s, sc, pose, on, np.array(cfg["flow"]), temp, [f[0] for f in fields], info)


def load_reference(cfg, sc, row, notify):
    p = solve_plan(cfg, sc, notify)
    if p.meta["token"] != row["token"]:
        raise ValueError("日计划配置或算法版本已变化，请重新生成")
    if row.get("applied"):
        notify("按日计划提前切换，重新复核本时刻的完整镜单")
        scheduled = apply_schedule(cfg, sc, row)
        scheduled.meta.update(
            method="日计划提前切换",
            reference_time=row["time"],
            single=p.meta["single"],
            original_token=row["token"],
        )
        p = scheduled
    if (
        p.code != row["plan_id"]
        or not all(v["check_pass"] for v in p.meta["checks"])
        or abs(p.meta["power_mw"] - row["power_mw"]) > 1.0e-7
        or p.temp[:, -1].max() > 565.0
    ):
        raise ValueError("日计划镜单未通过本次独立复核")
    return p


def check(payload):
    options, prev = payload
    cfg, sc = normalize(options)
    p = apply_schedule(cfg, sc, prev)
    left = min(c["left"] for c in p.meta["checks"])
    return dict(
        time=cfg["time"],
        from_time=prev["time"],
        plan_id=prev["plan_id"],
        dni=cfg["dni"],
        scenario_id=sc.id,
        power_mw=p.meta["power_mw"],
        min_left=left,
        panel=min(p.meta["checks"], key=lambda c: c["left"])["left_panel"],
        peak_a=p.temp[0, -1],
        peak_b=p.temp[1, -1],
        passed=bool(left >= 0 and p.temp[:, -1].max() <= 565.0),
        notice=NOTE,
    )


def amend(payload):
    # A previous plan can become unsafe just before the next reference. Try
    # advancing that reference, then recheck start, midpoint and end. No
    # invented interpolation of integer mirror masks or relaxed limit.
    cfg, previous, following, pair = payload
    candidate = dict(previous, applied=following["token"], plan_id=following["plan_id"])
    opts, sc = normalize(dict(cfg, time=previous["time"], dni=previous["dni"]))
    plan = apply_schedule(opts, sc, candidate)
    if not all(c["check_pass"] for c in plan.meta["checks"]) or plan.temp[:, -1].max() > 565.0:
        return None
    revised = []
    for r in pair:
        new = check((dict(cfg, time=r["time"], dni=r["dni"]), candidate))
        revised.append(dict(new, level=r["level"] + 1, terminal=r["terminal"], superseded=False))
    if not all(c["passed"] for c in revised):
        return None
    old_floor = min(previous["min_left"], *(c["min_left"] for c in pair))
    new_floor = min(*(c["left"] for c in plan.meta["checks"]), *(c["min_left"] for c in revised))
    if all(c["passed"] for c in pair) and new_floor <= old_floor:
        return None
    candidate.update(
        power_mw=plan.meta["power_mw"],
        online=int(plan.on.sum()),
        e1=following["e1"],
        min_left=min(c["left"] for c in plan.meta["checks"]),
        panel=min(plan.meta["checks"], key=lambda c: c["left"])["left_panel"],
        e1_heights=following["e1_heights"],
        peak_a=plan.temp[0, -1],
        peak_b=plan.temp[1, -1],
        gap_ok=True,
    )
    reason = dict(
        time=previous["time"],
        advanced_from=following["time"],
        initial=previous["plan_id"],
        plan_id=candidate["plan_id"],
        old_left=min(c["min_left"] for c in pair),
        new_left=min(c["min_left"] for c in revised),
        delta_mw=candidate["power_mw"] - previous["power_mw"],
        original_count=previous["online"],
        actual_count=candidate["online"],
        old_floor=old_floor,
        new_floor=new_floor,
        trigger="越线或超温" if not all(r["passed"] for r in pair) else "额外预留不足",
        notice=NOTE,
    )
    return candidate, revised, reason


def buffer_kw(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 50:
        raise ValueError("点间预留目标范围为 0 至 50 kW/m²")
    return float(value)


def schedule_margin(rows, history, target):
    """Include the *old* mirror list at a switch. Never infer this value from the new list."""
    seen = {row["time"]: [] for row in rows}
    for r in history:
        if not r["superseded"]:
            seen[r["from_time"]].append(r)
    if any(len(seen[r["time"]]) != 2 for r in rows[:-1]) or seen[rows[-1]["time"]]:
        raise ValueError("日计划点间复核有缺项")
    out = []
    for row in rows:
        group = seen[row["time"]]
        if any(q["plan_id"] != row["plan_id"] for q in group):
            raise ValueError("点间复核与实际镜单不匹配")
        tight = min([row, *group], key=lambda v: v["min_left"])
        out.append(
            dict(
                reference=row["time"],
                time=tight["time"],
                panel=tight.get("panel"),
                side="切换前" if tight.get("terminal") else "中点" if tight is not row else "起点",
                min_left=tight["min_left"],
                below=tight["min_left"] < target,
            )
        )
    return dict(
        target=target,
        tight=min(out, key=lambda v: v["min_left"]),
        shortfalls=sum(v["below"] for v in out),
        intervals=out,
    )


def run_day(request, notify=print, *, name=None, window=None, buffer=0.0):
    buffer = buffer_kw(buffer)
    cfg, sc = normalize(request)
    start = time.perf_counter()
    day_id = name or "DAY-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    dest = OUT / "days" / day_id
    dest.mkdir(exist_ok=False, parents=True)
    ensure_capacity(dest, 8)
    sample = static_snapshot(cfg)
    day = sample.start.normalize()
    ticks = pd.date_range(day, periods=96, freq="15min")
    site = sample.model.case.site
    heights, _ = sun.solar_position(ticks, site)
    reference = float(sun.dni_meinel(sun.vector_to_angles(sample.vector)[0], site.elevation_m))
    valid = heights >= 10
    if window:
        valid &= (ticks >= pd.Timestamp(window[0])) & (ticks <= pd.Timestamp(window[1]))
    stamps = ticks[valid]
    if len(stamps) < 2:
        raise ValueError("缺少稳定日照时段")

    def options(stamp):
        el = sun.solar_position(pd.DatetimeIndex([stamp]), site)[0][0]
        dni = float(sun.dni_meinel(el, site.elevation_m) * cfg["dni"] / reference)
        if dni > 1500:
            raise ValueError("晴空归一后的日内 DNI 超出模型范围，请核对输入辐照")
        return {**cfg, "time": stamp.isoformat(), "dni": dni}

    write(dest / "input.json", dict(cfg=cfg, afd=sc.info, day_id=day_id, version=VERSION, buffer=buffer))
    rows, history = [], []

    def run_group(pool, func, jobs, label):
        tasks = {pool.submit(func, v): i for i, v in enumerate(jobs)}
        out = []
        for i, task in enumerate(as_completed(tasks)):
            out.append(task.result())
            notify(f"{label} · {i + 1} / {len(tasks)}")
        return sorted(out, key=lambda r: r["time"])

    with ProcessPoolExecutor(
        max_workers=workers(), mp_context=mp.get_context("spawn"), initializer=limit
    ) as pool:
        rows = run_group(pool, point, [(options(t), 0) for t in stamps], "生成 15 分钟晴空镜单")
        todo = list(zip(rows, rows[1:]))
        for level in range(3):
            jobs = []
            for a, b in todo:
                t1, t2 = pd.Timestamp(a["time"]), pd.Timestamp(b["time"])
                jobs.extend([(options(t1 + (t2 - t1) / 2), a), (options(t2), a)])
            checks = run_group(pool, check, jobs, "复核点间热流与上一个镜单的末态")
            history.extend(
                dict(**r, level=level, terminal=r["time"] in {b["time"] for _, b in todo}) for r in checks
            )
            # A user-requested reserve applies at *every* subdivision. Delaying it
            # until a final advance can leave an interval whose next mask also
            # has little headroom at the start of the preceding interval.
            threshold = max(buffer, 2 if level == 0 else 0)
            next_pairs = {
                r["from_time"] for r in checks if not r["passed"] or r["min_left"] < threshold
            }
            if not next_pairs or level == 2:
                break
            extra = [(a, b) for a, b in todo if a["time"] in next_pairs]
            mid = run_group(
                pool,
                point,
                [
                    (
                        options(
                            pd.Timestamp(a["time"]) + (pd.Timestamp(b["time"]) - pd.Timestamp(a["time"])) / 2
                        ),
                        level + 1,
                    )
                    for a, b in extra
                ],
                "临界时段加密",
            )
            todo = []
            for (a, b), m in zip(extra, mid):
                todo.extend([(a, m), (m, b)])
            rows.extend(mid)
    rows.sort(key=lambda r: r["time"])
    last = {}
    for h in history:
        last[h["from_time"]] = h["level"]
    for h in history:
        h["superseded"] = h["level"] != last[h["from_time"]]
    remaining = [h for h in history if (not h["passed"] or h["min_left"] < buffer) and not h["superseded"]]
    changed = []
    if remaining:
        failed = {v["from_time"] for v in remaining}
        options = [
            (cfg, a, b, [q for q in history if not q["superseded"] and q["from_time"] == a["time"]])
            for a, b in zip(rows, rows[1:])
            if a["time"] in failed
        ]
        with ProcessPoolExecutor(
            max_workers=workers(), mp_context=mp.get_context("spawn"), initializer=limit
        ) as pool:
            for i, out in enumerate(pool.map(amend, options)):
                notify(f"尝试提前切换并复核 · {i + 1} / {len(options)}")
                if out is None:
                    continue
                new, checks, repair = out
                for q in options[i][3]:
                    q["superseded"] = True
                options[i][1].update(new)
                history.extend(checks)
                changed.append(repair)
        remaining = [h for h in history if not h["passed"] and not h["superseded"]]
        if changed:
            csv_out(dest / "corrections.csv", changed)
    # The left-limit check at a new reference can fail even when both endpoint
    # plans are independently valid. Keep those diagnostics in the calendar.
    for r in rows:
        r["gap_ok"] = not any(q["from_time"] == r["time"] for q in remaining)
    csv_out(dest / "day.csv", rows)
    csv_out(dest / "intervals.csv", history)
    csv_out(
        dest / "clock.csv",
        dict(
            time=ticks.astype(str),
            solar_elevation=heights,
            state=np.where(valid, "基准计划", "非稳定运行时段 · 未做启停仿真"),
            notice=NOTE,
        ),
    )
    margin = schedule_margin(rows, history, buffer)
    summary = dict(
        day_id=day_id,
        date=str(day.date()),
        cfg=cfg,
        scenario_id=sc.id,
        rows=rows,
        reference_count=len(stamps),
        checks=len(history),
        unresolved=len(remaining),
        gaps=remaining,
        repairs=changed,
        accepted=not remaining,
        margin=margin,
        target_met=not remaining and not margin["shortfalls"],
        elapsed=time.perf_counter() - start,
        notice=NOTE,
        method="Meinel 晴空按输入时刻的 DNI 比例归一，太阳高度≥10°；点间检查中点与切换前旧单",
        digest=digest(rows),
    )
    write(dest / "result.json", summary)
    return summary


if __name__ == "__main__":
    limit()
    report = run_day({})
    print(report["day_id"], len(report["rows"]), report["checks"], report["unresolved"], flush=True)
