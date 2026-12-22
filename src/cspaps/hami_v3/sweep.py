"""A/B/C/F comparisons. Each entry uses the web job executor, with independent state."""
from __future__ import annotations
from pathlib import Path
import time
import json
import shutil
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cspaps.hami_study import static_patterns
from .afd import BOOK, ALL, MODES, preset, resolve, line_example
from .common import OUT, ROOT, NOTE, key, snapshot, csv_out, write_json, json_safe, sha
from .jobs import execute, export, read
from .static import field_maps

STATIC=OUT/"static"


def scan_rows(full=True):
    jobs=[]
    for sev in BOOK["severity"]:
        code=sev+"-P3"
        jobs.append(("A-"+code,preset(code,initial_state="fixed_old")))
    for level in BOOK["severity"]:
        for shape in BOOK["profiles"]:
            code=level+"-"+shape
            if full or shape=="P3" or level=="S3":
                jobs.append(("B-"+code,preset(code)))
    for mode in MODES:
        jobs.append(("F-"+mode,preset("S3-P3",state_modifier=mode)))
    for mode in MODES:
        jobs.append(("F-fixed-"+mode,preset("S3-P3",state_modifier=mode,initial_state="fixed_old")))
    for level in BOOK["severity"]:
        jobs.append(("D-local-"+level+"-P3",preset(level+"-P3",scope="E1")))
    jobs.extend([("X-S3-P3-E1W1",preset("S3-P3",scope=["E1","W1"])),
                 ("X-S1-P3-E1",preset("S1-P3",scope="E1",initial_state="fixed_old")),
                 ("X-pilot-csv",preset("S3-P0",source="csv",scope="E1",
                  csv=(ROOT/"cases"/"hami_v3"/"profile_example.csv").read_text())),
                 ("X-wider-1450",preset("S5-P3",source="custom",mean_kw=1450)),
                 ("X-wider-1800",preset("S5-P3",source="custom",mean_kw=1800)),
                 ("X-wider-2100",preset("S5-P3",source="custom",mean_kw=2100))])
    return jobs


def collect(*, standalone=True):
    comparison,configs,curves=[],[],[]
    for folder in sorted(STATIC.iterdir()):
        if not folder.is_dir():
            continue
        if (folder/"failure.json").is_file():
            result=read(folder/"failure.json")
            result.pop("detail",None)
            result.pop("request",None)
        elif (folder/"checksums.json").is_file():
            result=read(folder/"summary.json")
        else:
            continue
        comparison.append(result)
        if not (folder/"config.json").exists():
            continue
        cfg=read(folder/"config.json")
        row={k:v for k,v in cfg.items() if k not in ("afd","permission","flows","initial_temp")}
        row.update(plan_id=result.get("plan_id"),mask_id=result.get("mask_id"),
                   effective_config=json.dumps(cfg,ensure_ascii=False,sort_keys=True))
        configs.append(row)
        if (folder/"curve.csv").exists():
            curves.append(pd.read_csv(folder/"curve.csv"))
    if comparison:
        # A later static scan must never truncate the joined E1 and event
        # catalogue. The report publishes the final pair after validation.
        for name, rows in (("afd_comparison.csv", comparison), ("afd_scenarios.csv", configs)):
            csv_out(STATIC/name, rows)
            if standalone and not (OUT/"manifest.json").exists():
                shutil.copyfile(STATIC/name, OUT/name)
    if curves:
        csv_out(OUT/"afd_profiles.csv",pd.concat(curves,ignore_index=True))
    csv_out(OUT/"dual_check.csv",line_example())


def sweep(full=True):
    s=snapshot()
    STATIC.mkdir(parents=True,exist_ok=True)
    jobs=scan_rows(full)
    # Shared optical factors depend only on geometry, sun, availability and exact target coordinates.
    # No limits, masks or thermal state are cached in this local list.
    t=time.perf_counter()
    library=[field_maps(s,p) for p in static_patterns(s.model)[1]]
    write_json(OUT/"cases"/"sweep.json",dict(input_id=s.signature,library_s=time.perf_counter()-t,
                                            levels=BOOK,experiments=jobs))
    for eid,spec in jobs:
        folder=STATIC/eid
        if (folder/"checksums.json").is_file():
            cfg=read(folder/"config.json")
            if cfg["scenario_id"]!=resolve(spec).id or cfg["input_id"]!=s.signature:
                raise ValueError("已有结果与新配置不同，请使用独立试验编号")
            continue
        # Same hypothetical branch flow 93% for the entire F comparison.
        # Fixed B00 at this flow can fail temperature independently of optical constraints.
        flow=(.93*426.8,)*2 if eid.startswith("F-") else (426.8,)*2
        r=execute(s,spec,folder,eid,library=library,flows=flow)
        print(eid, r.get("power_mw"),r.get("online"),r.get("hot_panel"),r["reason"],flush=True)
    collect()


if __name__=="__main__":
    with threadpool_limits(limits=1):
        sweep()
