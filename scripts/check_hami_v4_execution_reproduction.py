"""Pair web and CLI execution replays, including each member and acknowledgment."""

from __future__ import annotations

import argparse
import csv
import gzip
from pathlib import Path

from cspaps.hami_v4.execution import load_result
from cspaps.hami_v4.spec import OUT, digest, read, write


def verify(run, left, right):
    source = read(OUT / "runs" / run / "manifest.json")["files"]["scene.json"]
    a, b = (load_result(run, source, v) for v in (left, right))
    if left == right:
        raise ValueError("不能与同一试算自比")
    packet_columns = (
        "samples",
        "branches",
        "packets",
        "params",
        "gain_mwh",
        "comparison_allowed",
        "scene_sha",
        "inventory",
        "guard",
        "original_dt",
        "fault_kks",
        "order",
    )
    for k in packet_columns:
        if a[k] != b[k]:
            raise ValueError(k + " 不匹配")

    def ledger(trial):
        with gzip.open(
            OUT / "execution" / run / trial / "members.csv.gz", "rt", encoding="utf-8-sig", newline=""
        ) as stream:
            for row in csv.DictReader(stream):
                if row.pop("trial") != trial or row["scene_sha"] != source:
                    raise ValueError("逐镜动作与原归档不一致")
                yield row

    n = 0
    for x, y in zip(ledger(left), ledger(right), strict=True):
        if x != y:
            raise ValueError("逐镜对照不一致")
        n += 1
    return dict(
        run=run,
        first=left,
        second=right,
        params=a["params"],
        scene_sha=source,
        members=n,
        samples=len(a["samples"]),
        packets=len(a["packets"]),
        signature=digest({k: a[k] for k in packet_columns}),
        notice=a["notice"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("first")
    parser.add_argument("second")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = verify(args.run, args.first, args.second)
    if args.out:
        write(args.out, report)
    print(report)


if __name__ == "__main__":
    main()
