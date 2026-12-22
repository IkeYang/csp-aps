"""Paired V5 comparisons. One group varies weather/pump, the other varies only AFD."""
from __future__ import annotations

import csv
import math
import os
from pathlib import Path
from functools import lru_cache

from ..hami_v4.spec import ROOT, digest, normalize, read
from .afd import CONDITIONS, MODIFIERS, PROFILES

HOME = (Path(os.environ["HAMI_V5_SYNTHETIC"])/"examples" if os.getenv("HAMI_V5_SYNTHETIC")
        else ROOT / "results/hami_v5/prebuilt/examples")
# One common anchor belongs to both groups.
WEATHER = ["SIM-" + w.upper() for _, w, _, _ in CONDITIONS]
LIMITS = ["SIM-FIXED", "SIM-BREAK", "SIM-LOWER", "SIM-UPPER", "SIM-ENDS", "SIM-CENTER"]
IDS = tuple(dict.fromkeys(WEATHER + LIMITS))
EARLY = "V5-EARLY6"
PREBUILT = (*IDS, EARLY)
STUDY = ROOT / "results/hami_v4/sensitivity/SENS-20261219-003611-8db9be"


def configuration(identifier):
    if identifier == EARLY:
        return normalize(dict(read(STUDY / "config.json")["cfg"], early=6, lookahead=0))[0]
    if identifier not in IDS:
        raise ValueError("未知的模拟工况")
    weather = CONDITIONS[WEATHER.index(identifier)] if identifier in WEATHER else CONDITIONS[2]
    profile = PROFILES[LIMITS.index(identifier)] if identifier in LIMITS else PROFILES[1]
    return normalize(dict(weather=weather[1], pump=weather[2], scenario=profile[1], modifier=profile[2],
                          scope="E1", background="S3-P0"))[0]


def path(identifier):
    if not isinstance(identifier, str) or identifier not in PREBUILT:
        raise ValueError("模拟工况编号无效")
    return HOME / "runs" / identifier


def check_early_study(summary):
    """Match all four rebuilt policies to the same 6 s physical edge and original 0 s forecast."""
    seal = read(STUDY / "completed.json")
    expected = digest(configuration(EARLY))
    with (STUDY / "results.csv").open(encoding="utf-8-sig", newline="") as handle:
        records = list(csv.DictReader(handle))
    rows = {r["mode"]: r for r in records if r["study"] == "edge" and r["cfg_id"] == expected}
    if (len(records) != seal["count"] or set(rows) != {"hold", "conservative", "frozen", "aps"}
            or any(row["plan"] != seal["plan"] or row["experiment"] != seal["experiment"] or
                   row["scenario_id"] != seal["scenario_id"] for row in rows.values())):
        raise ValueError("云散灵敏度试验的镜单或工况编号不一致")
    for name, row in rows.items():
        branch = summary["fixed" if name == "frozen" else name]
        if (any(not math.isclose(float(row[key]), float(branch[key]), rel_tol=0., abs_tol=1.e-5)
                for key in ("peak_a", "peak_b", "energy", "temperature_s", "optical_s", "min_online", "changed"))
                or str(branch["passed"]) != row["passed"]):
            raise ValueError("云散复算与原始灵敏度试验不符 " + name)


@lru_cache(maxsize=len(IDS))
def manifest(identifier):
    value = read(path(identifier) / "manifest.json")
    cfg = configuration(identifier)
    required = {"aps", "conservative", "hold"}
    if identifier == EARLY:
        required.add("fixed")
        check_early_study(value["summary"])
    if (value["id"] != identifier or value["cfg"] != cfg or value["config_digest"] != digest(cfg)
            or value.get("origin") != "V4" or value["case"] != "V5/" + identifier
            or set(value["summary"]) != required):
        raise ValueError("模拟工况与预设输入不匹配")
    return value


def item(identifier):
    run = manifest(identifier)
    cfg, summary = run["cfg"], run["summary"]
    a, h, c = (summary[k] for k in ("aps", "hold", "conservative"))
    weather = CONDITIONS[WEATHER.index(identifier)] if identifier in WEATHER else CONDITIONS[2]
    profile = PROFILES[LIMITS.index(identifier)] if identifier in LIMITS else PROFILES[1]
    return dict(id=identifier, run=identifier, title=weather[0] + " · " + cfg["scenario"] + " / " + MODIFIERS[cfg["modifier"]], scenario=cfg["scenario"],
                weather=weather[0], profile=profile[0], modifier=MODIFIERS[cfg["modifier"]],
                weatherNote=weather[3], note=profile[3], sha=run["files"]["scene.json"],
                passed=a["passed"], held=h["passed"], conservative=c["passed"], actions=a["commands"],
                removed=a["removed"], aimed=a["aimed"], minMargin=a["min_left"], minOnline=a["min_online"],
                maxTemp=max(a["peak_a"], a["peak_b"]), first=h["first"], energy=a["energy"],
                gain=a["energy"] - c["energy"] if a["passed"] and c["passed"] else None)


def catalog():
    rows = {}
    for identifier in IDS:
        try:
            rows[identifier] = item(identifier)
        except (FileNotFoundError, KeyError, ValueError, TypeError):
            continue
    return dict(weather=[rows[k] for k in WEATHER if k in rows],
                limits=[rows[k] for k in LIMITS if k in rows])
