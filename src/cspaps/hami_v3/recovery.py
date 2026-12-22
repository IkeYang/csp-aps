"""Replay the recorded clock, then continue the same simulation to cover delayed peaks."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields, replace
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .afd import resolve
from .common import OUT, snapshot, csv_out, write_json, NOTE, key
from .event_library import Library, WINDOW
from .transient import EventClock, Trial
from .event_audit import audit_run, integrate_power
from .events import EVENT, code, tested_intervals
from .jobs import read

END = 720.
FOLDER = OUT / "recovery"


def load_clock(folder, src):
    if src["clock_source"] == "timing_replay":
        folder = folder.with_name(folder.name.rsplit("-",1)[0]+"-0p5")
        log=pd.read_csv(folder/"decisions.csv")
    else:
        log=pd.read_csv(folder/"decisions.csv",converters={k:float for k in ("solve_s","verify_s")})
    return {r.cycle:(r.solve_s,r.verify_s) for r in log.itertuples()}


def extend_group(root):
    with threadpool_limits(limits=1):
        s=snapshot()
        meta=read(root/"library.json")
        src=read(next(root.glob("*/event.json")))
        perm=meta["mask_scope"]
        if isinstance(perm,list):
            perm=tuple(perm)
        lib=Library(s,resolve(meta["scene"]["config"]),OUT/"static"/src["static_source"],
                    panel=src["panel"],permission=perm,cloud_panel=src["cloud_panel"])
        with np.load(root/"control_library.npz") as cat:
            if lib.id!=meta["library"] or not np.array_equal(cat["masks"],lib.masks):
                raise ValueError(root.name+" 控制库不同")
            np.testing.assert_allclose(lib.initial_temp,cat["initial_temp"],atol=1.e-9,rtol=0)
            lib.initial_temp=cat["initial_temp"]
            lib.initial_id=key(lib.initial_mask,lib.pose,lib.initial_temp,lib.initial_flow,s.vector,lib.tau)
        rows=[]
        for source in sorted(root.glob("*/event.json")):
            f=source.parent
            src=read(source)
            if lib.id!=src["library_id"] or (lib.initial_id!=src["initial_id"] and not src["clear_start"]):
                raise ValueError(f.name+" 来源不匹配")
            tr=Trial(**{field.name:src[field.name] for field in fields(Trial)})
            row=advance_tail(lib,tr,src,load_clock(f,src))
            rows.append(row)
        if root.name=="E-S5-P3":
            # The original 240 s stopping flag separated 3.75 s from 4 s only
            # because of the slow approach to equilibrium. Refine the actual frontier.
            for phase in (-.001,.001,5.,10.,14.9):
                series=f"E-S5-P3-r45-p{code(phase)}"
                for _ in range(6):
                    group=sorted((r for r in rows if r["series"]==series),key=lambda r:r["delay"])
                    midpoints=[(a["delay"]+b["delay"])/2 for a,b in zip(group,group[1:])
                               if a["passed"]!=b["passed"] and b["delay"]-a["delay"]>.16]
                    for delay in midpoints:
                        trial=Trial(phase=phase,ramp=45.,delay=delay)
                        name=series+"-d"+code(delay)
                        rows.append(advance_tail(lib,trial,dict(experiment=name,category="refinement",
                                                        series=series),None))
                    if not midpoints:
                        break
        csv_out(FOLDER/root.name/"summary.csv",rows)
        print(root.name,len(rows),sum(r["passed"] for r in rows),flush=True)
        return rows


def advance_tail(lib,tr,src,timings):
    started=time.perf_counter()
    parent=src["experiment"]
    eid="R-"+parent
    direct=timings is None
    root=FOLDER/("E-S5-P3" if direct else next(EVENT.glob("*/"+parent+"/event.json")).parent.parent.name)/eid
    cached=root/"summary.json"
    if cached.exists():
        row=read(cached)
        if row["library_id"]!=lib.id or row["end_s"]!=END or (row["initial_id"]!=lib.initial_id and not tr.clear_start):
            raise ValueError(eid+" 旧的延长试验不匹配")
        if direct or row["parent_mwh"]==src["energy_mwh"]:
            return row
    run=EventClock(lib,tr,eid,False,timings).run()
    mask=run.active.identity
    count=run.movecount.sum()
    if not direct and (mask!=src["plan_id"] or count!=src["actions"]):
        raise ValueError(eid+" 原时钟动作或最终镜单不符")
    run.extend(END)
    res=audit_run(run)
    row=res["summary"]
    frame=res["timeline"]
    before=frame[frame.time_s<=WINDOW[1]]
    energy=integrate_power(before.time_s.to_numpy(),before.power_mw.to_numpy())
    err=0. if direct else abs(energy-src["energy_mwh"])
    drift=max(abs(before.peak_a_c.max()-src.get("peak_a_c",before.peak_a_c.max())),
              abs(before.peak_b_c.max()-src.get("peak_b_c",before.peak_b_c.max())))
    if err>1.e-8 or drift>1.e-6:
        raise ValueError(f"{eid} 原窗口复现超差 {err}, {drift}")
    # Check final outlet trends across all five mass assumptions, with both circuits separate.
    end=res["salt"][:,:,:,-1]
    difference=np.abs(end[-1]-end[np.searchsorted(frame.time_s.to_numpy(),END-60)])
    stable=bool(difference.max()<=.01)
    if not stable and not row["truncated"]:
        row.update(truncated=True,passed=False,reason="tail_unsettled" if row["passed"] else row["reason"]+"|tail_unsettled")
    row.update(category=src["category"],series=src["series"],parent=None if direct else parent,
               cloud_panel=lib.cloud_panel,original_reason=src.get("reason"),original_pass=src.get("passed"),
               original_truncated=src.get("truncated"),parent_mwh=src.get("energy_mwh"),
               matched_mwh=energy,prefix_error_mwh=err if not direct else None,
               prefix_error_c=drift if not direct else None,tail_change_c=difference.max(),settled=stable,
               prefix_plan=mask,prefix_actions=count,elapsed_s=time.perf_counter()-started,
               clock_source="fresh" if direct else "measured_prefix_and_new_tail")
    root.mkdir(exist_ok=True,parents=True)
    tail=frame if direct else frame[frame.time_s>=WINDOW[1]]
    cols=["time_s","side","plan","state_index","recovery","online","power_mw","peak_kw","max_check",
          "min_left","domain","flow_a","flow_b","peak_a_c","peak_b_c"]+[k for k in frame if k.startswith("outlet_")]
    csv_out(root/"timeline.csv.gz",tail[cols])
    csv_out(root/"inventory.csv",res["masses"])
    csv_out(root/"decisions.csv",[r for r in run.decisions if direct or r["arrived_s"]>=WINDOW[1]])
    if run.movements:
        csv_out(root/"batches.csv",run.movements)
    write_json(cached,row)
    return row


def run_recovery(workers=5):
    roots=sorted((p.parent for p in EVENT.glob("*/library.json")),
                 key=lambda x: -len(list(x.glob("*/event.json"))))
    with ProcessPoolExecutor(max_workers=max(1,min(workers,8))) as pool:
        rows=[r for group in pool.map(extend_group,roots) for r in group]
    df=pd.DataFrame(rows)
    if df.experiment.duplicated().any():
        raise ValueError("重复的延长试验编号")
    csv_out(OUT/"recovery_summary.csv",df)
    windows=[]
    for key_,g in df[df.category.isin(["latency","reserve","refinement"])].groupby("series"):
        g=g.sort_values("delay")
        first=g.iloc[0]
        intervals=tested_intervals(g.to_dict("records"))
        windows.append(dict(series=key_,scenario=first.scenario,initial_id=first.initial_id,
                      strategy=first.strategy,phase=first.phase,ramp=first.ramp,reserve=first.reserve,
                      modifier=first.modifier,points=len(g),tested_delays_s="|".join(map(str,g.delay)),
                      passed_delays_s="|".join(map(str,g.loc[g.passed,"delay"])),
                      brackets=json.dumps(intervals),max_tested_pass_s=max((i["last"] for i in intervals),default=None),
                      above_fail_s=intervals[-1]["above_fail"] if intervals else None,
                      note=NOTE+"。延长至云散后720 s，末分钟两路全库存温差不大于0.01 ℃。"))
    csv_out(OUT/"recovery_windows.csv",windows)
    print("recovered",len(df),int(df.passed.sum()),flush=True)


if __name__=="__main__":
    run_recovery()
