#!/usr/bin/env python3
"""Recompute the recorded same-cell case comparisons used by the V5 UI."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from cspaps.hami_v5 import catalog


DEFAULT_OUT = Path("results/hami_v5/acceptance/case-cell-audit.json")


def run(out=DEFAULT_OUT):
    checks = []

    def compare(case, at, left, right, expected_cell, expected_margin):
        a = catalog.frame(case, left, at)
        b = catalog.frame(case, right, at)
        pa, pb = a["point"], b["point"]
        assert pa and pb, (case, at, "missing same-cell point")
        assert a["at"] == b["at"] == at, (case, at, a["at"], b["at"])
        assert pa["position"]["cell"] == pb["position"]["cell"] == expected_cell
        assert pa["position"]["grid"] == pb["position"]["grid"]
        assert abs(pa["margin"] - expected_margin) < 0.001
        assert abs(pa["margin"] - (pa["check"] - pa["fd"])) < 1e-9
        assert abs(pb["margin"] - (pb["check"] - pb["fd"])) < 1e-9
        result = dict(case=case, at=at, branches=[left, right], cell=expected_cell,
                      panel=pa["position"]["panel"], grid=pa["position"]["grid"],
                      marginA=pa["margin"], marginB=pb["margin"], fdA=pa["fd"], fdB=pb["fd"],
                      checkA=pa["check"], checkB=pb["check"],
                      fullFieldMinA=a["minMargin"], fullFieldMinB=b["minMargin"],
                      distinctFromDisplayGrid=True)
        checks.append(result)

    compare("B", 112, "aps", "hold", 43032, 126.174489)
    compare("M", 142.28125, "aps", "fixed", 44567, 0.347141)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(checks=checks, source="sealed V4 case optical archives",
                                   method="same stored dense grid cell, independent per-mirror Gaussian footprint sum",
                                   limits="simulated AFD and 5 percent reserve"), ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="指定核验 JSON 文件路径")
    run(parser.parse_args().out)
