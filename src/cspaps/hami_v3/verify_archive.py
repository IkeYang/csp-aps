"""Recompute both windows against the stored clock and compare the final executed state.

Only optical response tensors are shared. A fresh queue and thermal state are created
for each policy. No original event, input or action file is changed.
"""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields
from pathlib import Path
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .afd import resolve
from .common import OUT, NOTE, key, csv_out, snapshot, sha
from .event_audit import audit_run
from .event_library import Library
from .events import EVENT
from .jobs import read
from .recovery import END, FOLDER, load_clock
from .transient import EventClock, Trial

V = OUT / "validation"
FIELDS = ("energy_mwh","peak_kw","peak_a_c","peak_b_c","over_s","raw_over_s","over_temp_s",
          "invalid_s","max_check","min_left","actions","first_effective_s","from_detection_s")


def compare(run,record,extended):
    result=audit_run(run)
    d=result["summary"]
    df=result["timeline"]
    if extended:
        end=result["salt"][:,:,:,-1]
        diff=np.max(abs(end[-1]-end[np.searchsorted(df.time_s.to_numpy(),END-60)]))
        if diff>.01:
            d["passed"]=False
    err={}
    for name in FIELDS:
        x,y=record.get(name),d.get(name)
        err[name+"_error"]=0. if x is None and y is None else abs(x-y) if x is not None and y is not None else np.inf
    diff_mask=record["plan_id"]!=run.active.identity
    matches=(not diff_mask and record["passed"]==d["passed"] and d["initial_id"]==record["initial_id"]
             and max(err.values())<=1e-7)
    transitions=df.check_over.ne(df.check_over.shift(fill_value=False))
    points=df[transitions]
    found=df[~df.domain&df.check_over]
    # Primary timelines leave the whole-circle ratio unavailable if any screen is invalid.
    # Keep the separate, known-screen check so it can be audited under partial invalidity.
    row=dict(experiment=record["experiment"],window_s=d["window_s"],initial_id=d["initial_id"],
        mask_id=run.active.mask_id,plan_id=run.active.identity,matches=matches,mask_changed=diff_mask,
        passed=d["passed"],reason=record["reason"],recomputed_reason=d["reason"],**err,
        peak_kw=d["peak_kw"],max_check=d["max_check"],min_left=d["min_left"],energy_mwh=d["energy_mwh"],
        over_s=d["over_s"],known_over_while_invalid=d["known_over_during_invalid"],
        invalid_s=d["invalid_s"],first_known_violation_while_invalid_s=found.time_s.iloc[0] if len(found) else None,
        worst_known_left_while_invalid=found.known_min_left.min() if len(found) else None,
        first_over_s=d["first_over_s"],first_clear_sample_s=d["first_clear_sample_s"],
        last_over_s=d["last_over_s"],event_clear_s=d["optical_recovery_s"],
        first_effective_s=d["first_effective_s"],last_batch_s=d["last_batch_s"],
        first_detect_s=d["first_detect_s"],from_detection_s=d["from_detection_s"],
        episodes=int(points.check_over.sum()),sample_transitions=json.dumps(points.time_s.tolist()),
        solve_s=d["solve_s"],verify_s=d["verify_s"],notice=NOTE)
    return row


def verify_group(group):
    with threadpool_limits(limits=1):
        meta=read(EVENT/group/"library.json")
        folder=FOLDER/group
        saved=sorted(folder.glob("*/summary.json"))
        src=read(saved[0])
        permission=meta["mask_scope"]
        if isinstance(permission,list):
            permission=tuple(permission)
        s=snapshot()
        lib=Library(s,resolve(meta["scene"]["config"]),OUT/"static"/src["static_source"],
                    panel=src["panel"],permission=permission,cloud_panel=src["cloud_panel"])
        with np.load(EVENT/group/"control_library.npz") as c:
            if not np.array_equal(c["masks"],lib.masks) or not np.array_equal(c["kks"],s.kks):
                raise ValueError(group+" 控制镜清单不同")
            np.testing.assert_allclose(lib.initial_temp,c["initial_temp"],rtol=0.,atol=1.e-9)
            lib.initial_temp=c["initial_temp"]
            lib.initial_id=key(lib.initial_mask,lib.pose,lib.initial_temp,lib.initial_flow,s.vector,lib.tau)
        rows=[]
        for saved_path in saved:
            rec=read(saved_path)
            if rec["library_id"]!=lib.id or rec["input_id"]!=s.signature or rec["end_s"]!=END:
                raise ValueError(saved_path.parent.name+" 基准不一致")
            timings=load_clock(saved_path.parent,rec)
            if rec["parent"]:
                p=EVENT/group/rec["parent"]
                prefix=read(p/"event.json")
                timings.update(load_clock(p,prefix))
            tr=Trial(**{k.name:rec[k.name] for k in fields(Trial)})
            run=EventClock(lib,tr,rec["experiment"],False,timings).run()
            if rec["parent"]:
                rows.append(compare(run,prefix,False))
            run.extend(END)
            if any(d["cycle"] not in timings for d in run.decisions):
                raise RuntimeError(rec["experiment"]+" 缺时钟")
            rows.append(compare(run,rec,True))
        csv_out(V/"clock"/(group+".csv"),rows)
        print(group,len(rows),sum(int(not r["matches"]) for r in rows),"differences",flush=True)
        return rows


def verify_all(workers=4):
    groups=sorted([p.name for p in FOLDER.iterdir() if (p/"summary.csv").is_file()],
                  key=lambda n:-len(list((FOLDER/n).glob("*/summary.json"))))
    with ProcessPoolExecutor(max_workers=max(1,min(workers,8))) as pool:
        rows=[row for group in pool.map(verify_group,groups) for row in group]
    data=pd.DataFrame(rows).sort_values("experiment")
    csv_out(V/"clock_verification.csv",data)
    ids={p.parent.name for p in EVENT.glob("*/*/event.json")} | {p.parent.name for p in FOLDER.glob("*/*/summary.json")}
    if set(data.experiment)!=ids or data.experiment.duplicated().any():
        raise RuntimeError("时钟核对存在缺项或重复")
    if not data.matches.all():
        print(data[~data.matches].iloc[:8,:8].to_string(index=False))
        raise RuntimeError("原事件和时钟重放存在差异，见 validation/clock_verification.csv")
    print(len(data),"validated", data.known_over_while_invalid.sum(),"with concurrent domain/optical issues")


def compare_static(other):
    """Compare numerical decisions from a second clean CPU run, excluding wall times."""
    rows=[]
    for f in sorted((OUT/"static").glob("*/static.npz")):
        with np.load(f) as a,np.load(other/f.relative_to(OUT)) as b:
            c=read(f.with_name("summary.json"))
            d=read(other/f.relative_to(OUT).with_name("summary.json"))
            rows.append(dict(experiment=c["experiment"],scenario_id=c["scenario_id"],
                power_mw=c["power_mw"],delta_mw=c["power_mw"]-d["power_mw"],
                identical=(c["scenario_id"]==d["scenario_id"] and c["feasible"]==d["feasible"]
                           and set(a.files)==set(b.files) and all(np.array_equal(a[k],b[k]) for k in a)),
                note=NOTE,compared="masks, poses, flow, outlets, source contributions, q and L on 3 grids"))
    for f in sorted((OUT/"E1").glob("*/result.json")):
        original=read(f)
        repeated={entry["method"]:entry for entry in read(other/f.relative_to(OUT))}
        for a in original:
            b=repeated[a["method"]]
            same=all(a.get(k)==b.get(k) for k in ("scenario_id","background_id","feasible","reason","mask_id","plan_id"))
            power=a.get("power_mw")
            if a["feasible"]:
                name=f.with_name(a["method"]+".npz")
                with np.load(name) as x,np.load(other/name.relative_to(OUT)) as y:
                    same &= set(x.files)==set(y.files) and all(np.array_equal(x[k],y[k]) for k in x)
            rows.append(dict(experiment=a["experiment"]+"-"+a["method"],scenario_id=a["scenario_id"],
                 power_mw=power,delta_mw=power-b["power_mw"] if power is not None else None,
                 identical=same,compared="E1 per-mirror choice, flux and salt" if a["feasible"] else a["reason"],note=NOTE))
    for f in ("baseline.csv","baseline_stages.csv","mirror_power_delta.csv","sector_crosswalk.csv"):
        same_bytes=sha(OUT/f)==sha(other/f)
        same_data=same_bytes
        if f=="baseline_stages.csv":
            a,b=[pd.read_csv(root/f,dtype=str,keep_default_na=False) for root in (OUT,other)]
            same_data=a.drop(columns="elapsed_s").equals(b.drop(columns="elapsed_s"))
        rows.append(dict(experiment="B00",compared=f,identical=same_data,bytes_identical=same_bytes,
                         excluded_columns="elapsed_s" if f=="baseline_stages.csv" else None,note=NOTE))
    table=pd.DataFrame(rows)
    csv_out(V/"repeat_static.csv",table)
    print(len(table),"checked,",table.identical.sum(),"identical",flush=True)
    if not table.identical.all():
        print(table.loc[~table.identical].head().to_string(index=False))
        raise RuntimeError("复算有差异，请检查 repeat_static.csv")


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--compare-static",type=Path)
    args=parser.parse_args()
    if args.compare_static:
        compare_static(args.compare_static)
    else:
        verify_all(args.workers)
