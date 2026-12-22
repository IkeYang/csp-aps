"""Verify schedule exports, compare at exactly the same instants, and integrate with both switch sides."""

from __future__ import annotations

import argparse
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from check_hami_v4_evidence import need, verify_day

from cspaps.hami_v3.common import NOTE, csv_out, sha
from cspaps.hami_v4.resources import limit
from cspaps.hami_v4.server import get_day
from cspaps.hami_v4.spec import OUT, read, write


def trace(day_id, period):
    data = get_day(day_id, details=True)
    file = OUT / "days" / day_id / "schedule.zip"
    summary = verify_day(file)
    need(summary["id"] == day_id, "日计划编号")
    with ZipFile(file) as z, np.load(io.BytesIO(z.read("schedule.npz")), allow_pickle=False) as masks:
        on, pose = masks["on"], masks["pose"]
        keys = masks["kks"]
    changes = on[1:] != on[:-1]
    motion = on[1:] & on[:-1] & np.any(pose[1:] != pose[:-1], axis=2)
    loc = OUT / "validation" / "dense" / day_id / f"dense_{period}.csv"
    check = read(loc.with_suffix(".json"))
    need(
        sha(loc) == check["csv_sha256"] and check["digest"] == data["digest"] and check["id"] == day_id,
        "加密结果归属",
    )
    frame = pd.read_csv(loc, float_precision="round_trip")
    need(frame.shape[0] == check["points"] and (~frame.passed).sum() == check["failed"], "加密结果完整性")
    expected = {r["time"]: r["plan_id"] for r in data["rows"]}
    need(
        frame.reference.map(expected).eq(frame.plan_id).all() and set(frame.reference) == set(expected),
        "加密时钟镜单",
    )
    stamps = pd.to_datetime(frame.time, format="ISO8601")
    elapsed = (stamps - stamps.iloc[0]).dt.total_seconds()
    delta = np.diff(elapsed)
    need(
        np.all((delta >= 0) & (delta <= period)) and np.count_nonzero(delta == 0) == len(expected) - 1,
        "切换前后检查",
    )
    # One row per instant with the left/right limits of that instant. An inserted
    # midpoint is a real switch in one plan, but a smooth interval in the other.
    first = frame.groupby("time", sort=False).first()
    last = frame.groupby("time", sort=False).last()
    series = pd.DataFrame(
        dict(
            time=first.index,
            dni=first.dni,
            old=first.power_mw,
            new=last.power_mw,
            online=last.online,
            plan=last.plan_id,
            minimum=np.minimum(first.left, last.left),
        )
    ).reset_index(drop=True)
    target = data["margin"]["target"]
    ok = bool(data["accepted"] and check["failed"] == 0 and frame.left.min() >= target)
    summary.update(
        digest=data["digest"],
        step_s=period,
        points=len(frame),
        target_kw_m2=target,
        minimum_left=float(frame.left.min()),
        hottest_c=check["hottest"],
        qualified=ok,
        on_off_changes=changes.sum(),
        reaims=motion.sum(),
        switching_instants=np.count_nonzero((changes | motion).any(axis=1)),
        source=check["csv_sha256"],
    )
    return summary, series, keys, data["cfg"]


def compare(first, second, period, out):
    base, a, k0, c0 = trace(first, period)
    test, b, k1, c1 = trace(second, period)
    need(c0 == c1 and np.array_equal(k0, k1), "不同场景或镜序")
    need(
        a.time.equals(b.time) and np.allclose(a.dni, b.dni, rtol=0, atol=1e-8),
        "需对两方案采用相同积分时刻与 DNI",
    )
    times = pd.to_datetime(a.time, format="ISO8601")
    dt = (times.shift(-1) - times).dt.total_seconds().fillna(0)
    tab = pd.DataFrame(dict(time=a.time, duration_s=dt, dni=a.dni))
    for title, sub, details in [("base", a, base), ("buffer", b, test)]:
        energy = 0.5 * (sub.new + sub.old.shift(-1).fillna(0)) * dt / 3600
        details.update(energy_mwh_th=energy.sum(), mean_mirrors=(sub.online * dt).sum() / dt.sum())
        for col in ["plan", "online", "old", "new", "minimum"]:
            tab[title + "_" + col] = sub[col]
        tab[title + "_energy_mwh_th"] = energy
    ok = base["qualified"] and test["qualified"]
    diff = test["energy_mwh_th"] - base["energy_mwh_th"] if ok else None
    if ok:
        tab["delta_mwh_th"] = tab.buffer_energy_mwh_th - tab.base_energy_mwh_th
        tab["cumulative_delta_mwh_th"] = tab.delta_mwh_th.cumsum()
    tab["notice"] = NOTE
    out.mkdir(exist_ok=True, parents=True)
    result = dict(
        base=base,
        buffer=test,
        instants=len(times),
        integral_hours=dt.sum() / 3600,
        comparable=ok,
        delta_mwh_th=diff,
        delta_percent=100 * diff / base["energy_mwh_th"] if ok else None,
        method="同刻左右极限梯形积分，仅含稳定时段，瞬间切换，双路稳态",
        notice=NOTE,
    )
    csv_out(out / "paired.csv", tab)
    write(out / "paired.json", result)
    return result


if __name__ == "__main__":
    limit()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("buffer")
    parser.add_argument("--period", type=int, default=30)
    parser.add_argument("--out", type=Path, default=OUT / "validation" / "dense")
    args = parser.parse_args()
    print(compare(args.base, args.buffer, args.period, args.out))
