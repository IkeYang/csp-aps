#!/usr/bin/env python3
"""Check an isolated station against the user-provided, read-only feed_demo.py."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8769)
    p.add_argument("--demo", type=Path, required=True, help="Isolated copy of the supplied test generator")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    sample = args.demo.parent / "aps-sample.json"
    if sample.exists() and json.loads(sample.read_text())["source"] != "test":
        raise RuntimeError("Only a dedicated test directory may be used")

    def get(name):
        with urlopen(f"http://localhost:{args.port}/api/v5/{name}?source=file", timeout=5) as response:
            return json.load(response)

    prior = get("status")
    assert prior["file"]["path"] == sample.name
    assert prior["file"]["declared"] != "field"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Do not interrupt any upstream writer, even for a re-run.
    if prior["file"]["state"] == "good":
        raise ValueError("Test source is still active")
    start = time.monotonic()
    rows = []
    with subprocess.Popen([sys.executable, str(args.demo.resolve()), "--seconds", "38"]) as writer:
        while time.monotonic()-start < 48:
            f = get("current")
            q = f["quality"]
            if not rows or (q, f["seq"]) != (rows[-1]["state"], rows[-1]["seq"]):
                rows.append(dict(elapsed=round(time.monotonic()-start, 2), state=q, seq=f["seq"],
                                 age=f["age"], at=f["sampledAt"], provenance=f["provenance"],
                                 assessment=f["assessment"]["state"], reason=f["assessment"]["reason"]))
            assert f["assessment"]["state"] == "invalid" and f["scene"] is None and f["metrics"]["margin"] is None
            if writer.poll() is not None and q == "stale":
                break
            time.sleep(.25)
        writer.wait(timeout=8)
        if writer.returncode:
            raise RuntimeError(f"Dedicated input generator exited with {writer.returncode}")
    after = get("status")
    groups = get("actions")["batches"]
    g = next(x for x in groups if x["id"]=="SIM-0001")
    bad = [x for x in rows if x["state"] == "bad"]
    stable = sample.stat()
    stable_bytes = sample.read_bytes()
    stable_hash = hashlib.sha256(stable_bytes).hexdigest()
    time.sleep(5.25)
    later = sample.stat()
    unchanged_after_writer = (
        later.st_ino == stable.st_ino and later.st_size == stable.st_size
        and later.st_mtime_ns == stable.st_mtime_ns
        and hashlib.sha256(sample.read_bytes()).hexdigest() == stable_hash
    )
    checks = dict(
        qualityDrops=bool(bad),
        recovery=bool(bad) and any(x["state"] == "good" and x["seq"] > bad[-1]["seq"] for x in rows),
        ageExpires=rows[-1]["state"] == "stale" and rows[-1]["age"] > 5,
        sourceLabels=all(x["provenance"]=="file-demo" for x in rows if x["seq"]),
        noVirtualEffects=not g["complete"] and g["state"]=="effect-report"
            and set(g["counts"]) == {"request","ack","position","reported_effect"},
        virtualUnaffected=prior["virtual"]["session"]==after["virtual"]["session"]
            and after["virtual"]["seq"]-prior["virtual"]["seq"]>=40,
        noUpstreamWrites=unchanged_after_writer,
    )
    result = dict(start=prior["virtual"], end=after["virtual"], checks=checks, action=g, observations=rows,
                  unchangedAfterWriter=dict(sha256=stable_hash, size=stable.st_size,
                                            mtimeNs=stable.st_mtime_ns, recheckedAfterSeconds=5.25))
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(checks))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
