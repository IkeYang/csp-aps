#!/usr/bin/env python3
"""Measure and check a V5 Blender job while the monitor keeps sampling."""

import argparse
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8769)
    parser.add_argument("--monitor", type=int, default=8768)
    parser.add_argument("--mode", choices=("sample", "film"), default="sample")
    parser.add_argument("--duration", type=int, default=18)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--case", default="B")
    parser.add_argument("--quality", choices=("preview", "report", "exhibit"), default="report")
    parser.add_argument("--start", type=float, default=65)
    parser.add_argument("--speed", type=float, default=7)
    parser.add_argument("--cameras", default="2,3,6,7,8,1")
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--wait", type=float, default=7200.)
    parser.add_argument("--pause-resume", action="store_true")
    parser.add_argument("--branch", default="aps")
    parser.add_argument("--focus-id", help="工程镜号，保留前导零")
    parser.add_argument("--receiver-cell", type=int, help="显示格索引，不接受独立精核点号")
    parser.add_argument("--layer", choices=("margin", "material", "fd", "afd", "ratio"), default="material")
    parser.add_argument("--salt-paths", action="store_true")
    parser.add_argument("--rays", type=json.loads, help="与任务表单同构的光路设置 JSON")
    args = parser.parse_args()
    root = args.directory
    root.mkdir(parents=True, exist_ok=True)
    base = f"http://localhost:{args.port}/api/v5"
    observed = f"http://localhost:{args.monitor}/api/v5"

    def load(route, server=base):
        with urlopen(server + route, timeout=15) as reply:
            return json.load(reply)

    source = load("/cases/" + args.case)
    config = load("/config")
    options = dict(case=args.case, sha=source["sha"], mode=args.mode, quality=args.quality, branch=args.branch,
                   duration=args.duration, fps=args.fps, speed=args.speed, start=args.start,
                   style="custom", cameras=args.cameras.split(","), path=[])
    options.update(focusId=args.focus_id, receiverCell=args.receiver_cell, layer=args.layer,
                   saltPaths=args.salt_paths)
    if args.rays is not None:
        options["rays"] = args.rays
    (root / "options.json").write_text(json.dumps(options, ensure_ascii=False, indent=2), encoding="utf-8")
    first = load("/status", observed)
    pause_trace = []

    def control(action):
        request = Request(base + "/render/control",
                          data=json.dumps(dict(id=job_id, action=action)).encode(),
                          headers={"Content-Type": "application/json", "X-Hami-Console": config["token"]})
        with urlopen(request, timeout=20) as reply:
            return json.load(reply)

    job_id = None
    request = Request(base + "/render/jobs", data=json.dumps(options).encode(),
                      headers={"Content-Type": "application/json", "X-Hami-Console": config["token"]})
    with urlopen(request, timeout=20) as reply:
        job = json.load(reply)
    job_id = job["id"]
    (root / "submitted.json").write_text(json.dumps(job, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(job["id"], job["message"], flush=True)
    start = time.monotonic()
    active = []
    with (root / "status.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        while time.monotonic() - start <= args.wait:
            st = next(x for x in load("/render/jobs")["items"] if x["id"] == job["id"])
            m = load("/status", observed)
            v = m["virtual"]
            d = dict(job=st["state"], frames=st.get("progress"), message=st.get("message"),
                     session=v["session"], seq=v["seq"], input=v["state"],
                     counters=m["counters"], sampleP95=m["sampleP95"], forecastP95=m["forecastP95"])
            log.write(json.dumps(d, ensure_ascii=False) + "\n")
            active.append(d)
            if args.pause_resume and not pause_trace and st["state"] == "running" and (st.get("progress") or 0) >= max(2, st.get("frames", 8) // 8):
                ack = control("pause")
                deadline = time.monotonic() + 120
                while time.monotonic() < deadline:
                    st = next(x for x in load("/render/jobs")["items"] if x["id"] == job["id"])
                    if st["state"] == "paused":
                        break
                    time.sleep(.25)
                if st["state"] != "paused":
                    raise TimeoutError("渲染未能保留暂停帧")
                pause_trace.append(dict(request=ack, paused=st))
                resumed = None
                deadline = time.monotonic() + 90
                while time.monotonic() < deadline:
                    try:
                        resumed = control("resume")
                        break
                    except HTTPError as exc:
                        message = exc.read().decode("utf-8", errors="replace")
                        if "释放显存" not in message:
                            raise
                        time.sleep(.5)
                if resumed is None:
                    raise TimeoutError("暂停后的渲染任务无法重新排队")
                pause_trace[-1]["resume"] = resumed
                time.sleep(1.)
                continue
            if st["state"] in ("complete", "paused", "failed", "stopped"):
                break
            time.sleep(5.)
    after = load("/status", observed)
    changed = {k: after["counters"].get(k, 0) - first["counters"].get(k, 0)
               for k in set(after["counters"]) | set(first["counters"])}
    elapsed = time.monotonic() - start
    checks = dict(
        renderComplete=st["state"] == "complete",
        pauseConfirmed=not args.pause_resume or bool(pause_trace and pause_trace[-1].get("resume")),
        archiveMatched=(st["sha"] == source["sha"] and st.get("terrainSha") == source["geometry"]["farTerrain"]["sha"]),
        continuous=all(x["session"] == first["virtual"]["session"] and x["input"] == "good" for x in active)
        and after["virtual"]["seq"] - first["virtual"]["seq"] >= int(elapsed) - 2
        and not changed.get("missedTicks", 0) and not changed.get("tickErrors", 0),
        predictionWithinCycle=not changed.get("lateForecasts", 0) and not changed.get("forecastErrors", 0)
        and changed.get("publishedForecasts", 0) > 0,
    )
    result = dict(job=st, seconds=elapsed, before=first, after=after, change=changed,
                  pauseResume=pause_trace, checks=checks)
    (root / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"id": job["id"], "elapsed": elapsed, "checks": checks}, ensure_ascii=False), flush=True)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
