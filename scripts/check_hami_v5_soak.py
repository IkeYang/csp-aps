#!/usr/bin/env python3
"""Observe a running V5 monitor without opening a browser or controlling the source."""

import argparse
import json
import math
import time
from pathlib import Path
from urllib.request import urlopen


def get(url, endpoint):
    with urlopen(url + endpoint, timeout=7) as handle:
        return json.load(handle)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--duration", type=float, default=7200)
    p.add_argument("--interval", type=float, default=15)
    p.add_argument("--dni", action="store_true", help="Check sampled ground DNI and rotating preview offsets")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.duration <= 0 or args.interval <= 0:
        p.error("duration and interval should be positive")
    url = f"http://localhost:{args.port}/api/v5"
    first = get(url, "/status")
    if args.dni:
        from check_hami_v5_dni import verify, verify_forecast
        layout = get(url, "/layout")
    start = time.monotonic()
    runs = []
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "samples.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        idx = 0
        while True:
            next_t = min(idx * args.interval, args.duration)
            time.sleep(max(0.0, start + next_t - time.monotonic()))
            tick = time.monotonic() - start
            try:
                a, v = get(url, "/status"), get(url, "/current")
                pred = v["assessment"]
                row = dict(elapsed=tick, session=v["session"], seq=v.get("seq"), at=v["sampledAt"],
                           simSecond=v["simSecond"], quality=v["quality"], age=v.get("age"),
                           forecast=pred["state"], forecastId=pred.get("forecastId"),
                           forecastAge=pred.get("age"), powerMW=v["metrics"].get("powerMW"),
                           online=v["metrics"].get("mirrors"), moving=(v.get("plan") or {}).get("moving"),
                           counters=a["counters"], sampleP95=a["sampleP95"], sampleMax=a["sampleMax"],
                           forecastP95=a["forecastP95"], forecastMax=a["forecastMax"])
                if args.dni and v["quality"] == "good":
                    scene = get(url, "/scene?id=" + v["scene"]["id"])
                    current = verify(scene, layout)
                    assert (scene["seq"], scene["simAt"]) == (v["seq"], v["simAt"])
                    assert abs(current["mean"] - v["metrics"]["dni"]) < 1.e-6
                    assert current["underCloudActive"] == v["metrics"]["shaded"]
                    row["ground"] = current
                    if "hold" in pred.get("branches", []):
                        offset = (0, 30, 60, 120, 180)[idx % 5]
                        row["preview"] = verify_forecast(lambda path: get(url, "/" + path), v, layout,
                                                          wait_seconds=10., offset_subset=[offset])
            except (TimeoutError, ValueError, OSError, AssertionError, KeyError) as err:
                row = dict(elapsed=tick, error=repr(err))
            log.write(json.dumps(row, separators=(",", ":"), ensure_ascii=False)+"\n")
            runs.append(row)
            if tick >= args.duration:
                break
            idx += 1
    elapsed = runs[-1]["elapsed"] - runs[0]["elapsed"]
    good = [r for r in runs if r.get("quality") == "good"]
    end = get(url, "/status")
    stats = {k: end["counters"].get(k, 0) - first["counters"].get(k, 0) for k in set(
        end["counters"]) | set(first["counters"])}
    sessions = sorted({r["session"] for r in runs if r.get("session")})
    monotonical = all(a["seq"] is not None and b["seq"] is not None
                      and b["seq"] > a["seq"] and b["simSecond"] > a["simSecond"] for a, b in zip(good, good[1:]))
    fresh = max((r["age"] for r in good if r.get("age") is not None), default=math.inf)
    gain = (good[-1]["seq"] - good[0]["seq"]) if good and monotonical else 0
    bound = int(elapsed) - 2
    summary = dict(
        elapsed=elapsed, polls=len(runs), good=len(good), freshMax=fresh, sessions=sessions,
        ticks=stats, sampleGain=gain, steadyClock=monotonical,
        lastVirtual=good[-1] if good else None,
        passed=(len(good) == len(runs) and len(sessions) == 1 and fresh < 5 and monotonical
                and gain >= bound and stats.get("tickErrors", 0) == stats.get("forecastErrors", 0) == 0
                and stats.get("missedTicks", 0) == stats.get("lateForecasts", 0) == 0
                and stats.get("publishedForecasts", 0) > 0),
    )
    if args.dni:
        checked = [r["ground"] for r in good if "ground" in r]
        previews = [value for r in good for value in r.get("preview", {}).get("forecast", [])]
        offsets = sorted({r["offset"] for r in previews})
        summary["dni"] = dict(current=len(checked), previews=len(previews), offsets=offsets,
                              maxRasterError=max((r["maxRasterError"] for r in checked + previews), default=None))
        summary["passed"] &= (len(checked) == len(runs) and
                              (len(runs) < 10 or offsets == [0, 30, 60, 120, 180]))
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
