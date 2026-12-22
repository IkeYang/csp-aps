#!/usr/bin/env python3
"""Audit a virtual station's stored sample clock, never synthesizing lost samples."""
import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path


def inspect(path, session, lower=0, upper=None):
    where = "source='virtual' AND session=? AND seq BETWEEN ? AND ?"
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if not session:
            session = db.execute("SELECT session FROM samples WHERE source='virtual' ORDER BY received DESC LIMIT 1").fetchone()[0]
        rows = db.execute(
            f"SELECT seq, received, json_extract(payload,'$.sampledAt'), json_extract(payload,'$.simSecond') "
            f"FROM samples WHERE {where} ORDER BY seq", (session, lower, upper or 2**62))
        previous = start = None
        count, gaps, max_interval = 0, [], 0.
        for seq, received, iso, sec in rows:
            count += 1
            if start is None:
                start = dict(seq=seq, sampledAt=iso, simSecond=sec)
            if previous:
                interval = received - previous[1]
                max_interval = max(interval, max_interval)
                if seq != previous[0]+1 or sec - previous[3] != 1.:
                    gaps.append(dict(afterSeq=previous[0], previous=previous[2], nextSeq=seq, at=iso,
                                     elapsed=round(interval, 4), missingSeconds=sec-previous[3]-1.))
            previous = seq, received, iso, sec
    if not previous:
        raise ValueError("No samples for session and range")
    return dict(session=session, samples=count, start=start,
                end=dict(seq=previous[0], sampledAt=previous[2], simSecond=previous[3]),
                maxInterval=round(max_interval, 4), missingSeconds=sum(g["missingSeconds"] for g in gaps), gaps=gaps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", type=Path, nargs="+")
    parser.add_argument("--session")
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--last", type=int)
    args = parser.parse_args()
    print(json.dumps({str(db.parent.name): inspect(db, args.session, args.first, args.last) for db in args.db},
                     ensure_ascii=False, indent=2))
