"""Subdivide every operating interval of a sealed schedule. Check old and new masks at switches.

Offline optical / steady salt spot checks only. They cannot establish transition or startup safety.
"""

from __future__ import annotations

import argparse
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from cspaps import sun
from cspaps.hami import salt_temperatures
from cspaps.hami_v3.common import NOTE, csv_out, heat, incident, means, sha
from cspaps.hami_v4.day_export import checked_plan
from cspaps.hami_v4.plans import beams, static_snapshot
from cspaps.hami_v4.resources import ensure_capacity, limit, workers
from cspaps.hami_v4.server import get_day
from cspaps.hami_v4.spec import OUT, normalize, write


def initialize(cfg):
    global scene, spec, opts, scale
    limit()
    opts, spec = normalize(cfg)
    scene = static_snapshot(opts)
    scale = opts["dni"] / float(
        sun.dni_meinel(sun.vector_to_angles(scene.vector)[0], scene.model.case.site.elevation_m)
    )


def evaluate(pair):
    row, nxt, period = pair
    times = [pd.Timestamp(row["time"])]
    if nxt:
        end = pd.Timestamp(nxt["time"])
        n = int(np.ceil((end - times[0]).total_seconds() / period))
        n += n % 2  # include exact midpoint and final instant of previous mask
        times = pd.date_range(times[0], end, periods=n + 1)
    stamps = pd.DatetimeIndex(times)
    site = scene.model.case.site
    el, az = sun.solar_position(stamps, site)
    dni = sun.dni_meinel(el, site.elevation_m) * scale
    vectors = sun.sun_vector(el, az)
    on, pose = checked_plan(row, spec.id, scene.available, OUT / "plans")
    result = []
    for j, ts in enumerate(stamps):
        b = beams(scene, pose, vector=vectors[j], dni=dni[j])
        fields = [incident(b, g, on) for g in scene.grids]
        loads = heat(fields[0], scene.grids[0])
        temp = salt_temperatures(loads, opts["flow"])
        left = float("inf")
        for g, q in zip(scene.grids, fields):
            margin = spec.check * spec.grid(g, scene.model.rec, means(temp), opts["flow"]) - q
            k = np.argmin(margin)
            if margin[k] < left:
                left = margin[k]
                label = f"{g.shape[1]}×{g.shape[0]}"
                panel = int(g.panel[k])
                cell = int(k)
                z = g.cell_z[k]
                angle = g.azimuth_deg[k % g.shape[1]]
        if j == 0 and (abs(row["min_left"] - left) > 1.0e-7 or abs(row["power_mw"] - loads.sum()) > 1.0e-7):
            raise ArithmeticError("镜单起点与归档不一致")
        result.append(
            dict(
                time=ts.isoformat(),
                reference=row["time"],
                plan_id=row["plan_id"],
                dni=dni[j],
                power_mw=loads.sum(),
                online=row["online"],
                grid=label,
                cell=cell,
                panel=spec_panel(panel),
                z=z,
                az_deg=angle,
                left=left,
                temp_a=temp[0, -1],
                temp_b=temp[1, -1],
                passed=bool(left >= 0 and temp[:, -1].max() <= 565),
                side="before" if nxt and ts == stamps[-1] else "after",
                notice=NOTE,
            )
        )
    return result


def spec_panel(p):
    return "E" + str(p + 1) if p < 8 else "W" + str(16 - p)


def main():
    limit()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day")
    parser.add_argument("--period", type=int, default=30, choices=[5, 10, 15, 30, 60])
    args = parser.parse_args()
    data = get_day(args.day)
    dest = OUT / "validation" / "dense" / args.day
    dest.mkdir(parents=True, exist_ok=True)
    ensure_capacity(dest, 2)
    start = time.perf_counter()
    records = []
    rows = data["rows"]
    jobs = [(a, b, args.period) for a, b in zip(rows, rows[1:] + [None])]
    with ProcessPoolExecutor(
        max_workers=workers(),
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize,
        initargs=(data["cfg"],),
    ) as pool:
        for i, group in enumerate(pool.map(evaluate, jobs)):
            records.extend(group)
            if i % 5 == 0:
                print(i + 1, len(jobs), len(records), min(r["left"] for r in records), flush=True)
                csv_out(dest / "in_progress.csv", records)
    file = dest / f"dense_{args.period}.csv"
    csv_out(file, records)
    (dest / "in_progress.csv").unlink(missing_ok=True)
    summary = dict(
        id=args.day,
        digest=data["digest"],
        max_step_s=args.period,
        points=len(records),
        min_left=min(records, key=lambda r: r["left"]),
        hottest=max(max(r["temp_a"], r["temp_b"]) for r in records),
        failed=sum(not r["passed"] for r in records),
        seconds=time.perf_counter() - start,
        csv_sha256=sha(file),
        notice=NOTE,
    )
    write(file.with_suffix(".json"), summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
