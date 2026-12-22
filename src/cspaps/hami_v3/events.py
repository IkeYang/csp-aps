"""Executable event suite, replay serializer and latency scans for the offline APS UI."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,replace
import itertools
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .afd import ALL,resolve,preset,finite
from .common import OUT, NOTE, NAMES, GRIDS, MASS, snapshot, key, csv_out, write_json, sha
from .event_audit import experiment
from .event_library import Library, mixed, WINDOW
from .jobs import read
from .static import sector_maps
from .transient import Trial,actual_beams

EVENT=OUT/"events"
DELAYS=(0,1,3,5,10,15)
PHASES=(-.001,.001,5.,10.,14.9)
RESERVES=(.05,.10,.15,.2,.25,.3,.4,.6,.8,1.)
CAPTION="在途光斑按端点延迟切换，扫掠路径未校核。"+NOTE


def save_test(result,folder,detail=False):
    folder.mkdir(exist_ok=True,parents=True)
    r=result["summary"]
    run=result["run"]
    df=result["timeline"]
    csv_out(folder/"timeline.csv",df)
    csv_out(folder/"inventory.csv",result["masses"])
    csv_out(folder/"event_grids.csv",[dict(experiment=run.eid,**x) for x in result["grids"]])
    csv_out(folder/"decisions.csv",run.decisions)
    csv_out(folder/"batches.csv",run.movements if run.movements else
            pd.DataFrame(columns=["experiment","cycle","batch","leave_s","arrival_s","executed"]))
    csv_out(folder/"event_iterations.csv",run.iterations if run.iterations else
            pd.DataFrame(columns=["experiment","cycle","iteration","stop"]))
    csv_out(folder/"actions_by_sector.csv",dict(experiment=run.eid,sector=NAMES,
            added=run.by_sector[:,0],removed=run.by_sector[:,1],retargeted=run.by_sector[:,2]))
    if detail:
        if run.records:
            table=pd.concat(run.records,ignore_index=True)
        else:
            table=pd.DataFrame(columns=["experiment","cycle","batch","kks","status","arrival_s"])
        csv_out(folder/"mirror_actions.csv.gz",table)
        states=list(run.frames.values())
        np.savez_compressed(folder/"trajectory.npz",t=df.time_s.to_numpy(),
                  recovery=df.recovery.to_numpy(),salt=result["salt"],factor=result["all_corr"],
                  heat=result["heat"],state_index=df.state_index.to_numpy(),
                  number=np.array([f.number for f in states]),masks=np.array([f.on for f in states]),
                  pose_ids=np.array([f.pose_ids for f in states]))
    csv_out(folder/"event_summary.csv",[r])
    write_json(folder/"event.json",r)


def replay_frames(result):
    run=result["run"]
    df=result["timeline"]
    ts=df.time_s.to_numpy()
    lib=run.lib
    g=lib.s.grids[0]
    # Include regular checkpoints as well as both sides of every physical
    # change and every extremum, even if a violation only lasted milliseconds.
    choose=set([0,len(ts)-1])
    for t in np.arange(ts[0],ts[-1]+1,15):
        choose.add(int(np.argmin(np.abs(ts-t))))
    for k in np.flatnonzero((np.diff(df.state_index)!=0)|(np.abs(np.diff(df.recovery))>.5)):
        choose.update([int(k),int(k+1)])
    for column in ("domain","check_over","raw_over","work_over"):
        for i in np.flatnonzero(np.diff(df[column].to_numpy().astype(int))):
            choose.update([int(i),int(i+1)])
    for var in ("peak_kw","max_check","peak_a_c","peak_b_c"):
        if df[var].notna().any():
            choose.add(int(df[var].idxmax()))
    if df.min_left.notna().any():
        choose.add(int(df.min_left.idxmin()))
    frames=[]
    sources={}
    for i in sorted(choose):
        row=df.iloc[i]
        f=run.frames[row.state_index]
        if f.number not in sources:
            sources[f.number]=[sector_maps(lib.s,actual_beams(lib,f.on,f.pose_ids,x),f.on,g)
                               for x in (0.,1.)]
        q=mixed(*f.flux[0],row.recovery)
        sec=mixed(*sources[f.number],row.recovery)
        if not np.allclose(sec.sum(axis=0),q,rtol=2.e-10,atol=2.e-9):
            raise ArithmeticError("来源扇区通量未闭合")
        lim=lib.shape[0]*result["corr"][i,g.panel]
        if not np.isfinite(lim).all():
            lim=[float(v) if np.isfinite(v) else None for v in lim]
        ok=bool(row.domain and not row.check_over and max(row.peak_a_c,row.peak_b_c)<=565)
        frame=dict(time=row.time_s,side=row.side,q=q,L=lim,source=sec.argmax(axis=0),
                   source_kw=sec.max(axis=0),pose=lib.poses[max(f.pose_id,0)],power=row.power_mw,
                   online=int(f.on.sum()),flows=[row.flow_a,row.flow_b],outlet=result["salt"][i,2],
                   passing=ok,mask=f.on.astype(int),plan=f.identity,block="event",step=i,
                   tau=row.recovery,valid=bool(row.domain),target_dni=row.target_dni,
                   ratio=None if pd.isna(row.max_check) else row.max_check,
                   peak_a=row.peak_a_c,peak_b=row.peak_b_c,mask_id=f.mask_id)
        if f.pose_id<0:
            frame["actual_poses"]=lib.poses[f.pose_ids,lib.s.sector]
        frames.append(frame)
    return frames


def ui_event(s,sc,folder,panel,options,frozen=None):
    if not isinstance(options,dict) or set(options)-{"strategy","delay","permission","ramp","phase",
                                                    "reserve","pump","high_pump","lead"}:
        raise ValueError("无效的事件参数")
    permission=options.get("permission","all")
    tr=Trial(strategy=options.get("strategy","D3"),delay=finite(options.get("delay",1.),"执行延迟",0,60),
             ramp=finite(options.get("ramp",0.),"恢复时间",0,180),
             phase=finite(options.get("phase",-.001),"相位",-14.999,14.999),
             pump=finite(options.get("pump",.8),"泵速",.01,10),
             lead=finite(options.get("lead",0.),"预知时间",0,60),
             high_pump=options.get("high_pump",False),
             reserve=finite(options.get("reserve",.4),"预留",0,1) if options.get("strategy")=="D4" else 0.)
    lib=Library(s,sc,folder,panel,permission,fixed=sc.cfg["initial_state"]=="fixed_old",frozen=frozen)
    lib.diagnostic(folder)
    meta=read(folder/"config.json")
    meta.update(event=asdict(tr),initial_id=lib.initial_id,dynamic_permission=dict(
        aim=panel if tr.strategy not in ("D0","D1") else None,
        dispatch=permission if tr.strategy not in ("D0","D2") else None,
        audit=ALL),initial_salt=lib.initial_temp,initial_flow=lib.initial_flow,
        cloud="E2 analogue on "+panel,assumption=CAPTION,library=lib.id)
    write_json(folder/"config.json",meta)
    result=experiment(lib,tr,meta["experiment"],detail=True)
    save_test(result,folder,True)
    write_json(folder/"replay.json",dict(scenario_id=sc.id,input_id=s.signature,summary=result["summary"],
        frames=replay_frames(result),batches=result["run"].movements,decisions=result["run"].decisions,
        event_grids=result["grids"],masses=result["masses"],notice=CAPTION))
    return result["summary"]


def code(v):
    return f"{v:g}".replace("-","m").replace(".","p")


def tested_intervals(rows):
    """Return sampled passing runs and the immediate tested neighbours, no extrapolation."""
    rows=sorted(rows,key=lambda row:row["delay"])
    idx=0
    ranges=[]
    while idx<len(rows):
        if not rows[idx]["passed"]:
            idx+=1
            continue
        begin=idx
        while idx+1<len(rows) and rows[idx+1]["passed"]:
            idx+=1
        ranges.append(dict(first=rows[begin]["delay"],last=rows[idx]["delay"],
                           below_fail=rows[begin-1]["delay"] if begin else None,
                           above_fail=rows[idx+1]["delay"] if idx+1<len(rows) else None))
        idx+=1
    return ranges


def group_matrix(lib,root,prefix,primary=True):
    results=[]
    def evaluate(name,category,trial,detail=False,latencies=None,series=""):
        eid=prefix+"-"+name
        folder=root/eid
        save=folder/"event.json"
        if save.is_file():
            row=read(save)
            if (row["library_id"]!=lib.id or any(row[k]!=v for k,v in asdict(trial).items())
                    or row["category"]!=category or row["scenario_id"]!=lib.sc.id):
                raise ValueError(eid+" 已有结果和当次配置不符")
        else:
            result=experiment(lib,trial,eid,detail,latencies)
            row=result["summary"]
            row.update(category=category,series=series,detail=detail,clock_source=
                       "timing_replay" if latencies is not None else "wall_measured",
                       cloud_panel=lib.cloud_panel)
            save_test(result,folder,detail)
        results.append(row)
        if detail or len(results)%30==0:
            print(eid,row["reason"],row["energy_mwh"],row["over_s"],row["peak_a_c"],flush=True)
        return row
    def scan(name,base,category="latency"):
        rows=[]
        def add(d):
            row=evaluate(name+"-d"+code(d),category,replace(base,delay=d),series=prefix+"-"+name)
            rows.append(row)
        for d in DELAYS:
            add(d)
        for _ in range(4):
            rows.sort(key=lambda row:row["delay"])
            split=[.5*(a["delay"]+b["delay"]) for a,b in zip(rows,rows[1:])
                   if a["passed"]!=b["passed"] and b["delay"]-a["delay"]>.25]
            for d in split:
                add(d)
        return rows
    for mode in ("D0","D1","D2","D3"):
        evaluate(mode,"policy",Trial(strategy=mode),True)
    evaluate("ideal","ideal",Trial(ideal=True,delay=0),True)
    evaluate("D4","policy",Trial(strategy="D4",reserve=.4),True)
    for ramp in (0.,45.):
        for ph in PHASES:
            name=f"r{code(ramp)}-p{code(ph)}"
            if primary or ph in PHASES[:2]:
                scan(name,Trial(phase=ph,ramp=ramp))
            else:
                evaluate(name,"phase",Trial(phase=ph,ramp=ramp))
    for ph in PHASES[:2]:
        for r in (RESERVES if primary else (.1,.25,.4,.6,1.)):
            scan("p"+code(ph)+"-v"+code(r),Trial(phase=ph,strategy="D4",reserve=r),"reserve")
        for lead in [1.,5.,10.,15.,20.,30.,45.]:
            evaluate("p"+code(ph)+"-lead"+code(lead),"lead",Trial(phase=ph,lead=lead,delay=3))
    for ph in PHASES[:2]:
        evaluate("pump-high-"+code(ph),"flow",Trial(phase=ph,high_pump=True))
        evaluate("pump-slow-"+code(ph),"flow",Trial(phase=ph,pump=.35))
    if primary:
        for ph in PHASES:
            scan("mask-p"+code(ph),Trial(strategy="D1",phase=ph))
        for label,tr in [
                ("fast-pump",Trial(pump=1.6)),
                ("slow-ramp",Trial(phase=.001,ramp=45,pump=.35)),
                ("high-under-D4",Trial(strategy="D4",reserve=.4,high_pump=True)),
                ("ack",Trial(phase=.001,lost_ack=True)),
                ("timeout",Trial(phase=.001,timeout=True)),
                ("inflight",Trial(phase=.001,delay=20)),
                ("refused",Trial(phase=.001,refuse=.05)),
                ("batches",Trial(phase=.001,batch_size=800,spacing=.5))]:
            evaluate(label,"fault" if label not in ("fast-pump","slow-ramp","high-under-D4") else "flow",tr,True)
        # Replaying measured per-cycle solve/verify times isolates the effect of dt.
        for label,trial in [("D0",Trial(strategy="D0")),("D1",Trial(strategy="D1")),
                ("D2",Trial(strategy="D2")),("D3",Trial()),("D4",Trial(strategy="D4",reserve=.4)),
                ("ramp",Trial(phase=5,ramp=45)),("adverse",Trial(phase=.001)),
                ("ideal",Trial(ideal=True,delay=0))]:
            timings=None
            for step in (.5,.25,.125):
                name="dt-"+label+"-"+code(step)
                r=evaluate(name,"convergence",replace(trial,dt=step),False,timings,prefix+"-"+label)
                if timings is None:
                    table=pd.read_csv(root/r["experiment"]/"decisions.csv")
                    timings={v.cycle:(v.solve_s,v.verify_s) for v in table.itertuples()}
        evaluate("steady","steady",Trial(strategy="D0",clear_start=True),True)
    csv_out(root/"event_summary.csv",results)
    return results


def event_sets():
    return [("E-"+name,"B-"+name) for name in ("S3-P0","S1-P3","S3-P3","S5-P3")]+[
            ("EF-"+m,"F-"+m) for m in ("off_fixed","temperature","flow","combined")]


def run_series(spec):
    prefix,static=spec
    root=EVENT/prefix
    with threadpool_limits(limits=1):
        folder=OUT/"static"/static
        s=snapshot()
        if not (folder/"checksums.json").is_file():
            from .static import write_static
            from .jobs import export
            sc=resolve(preset("S3-P3",state_modifier=static[2:]) if static.startswith("F-") else static[2:])
            flow=(.93*426.8,)*2 if static.startswith("F-") else (426.8,)*2
            write_static(s,sc,folder,static,flows=flow)
            export(s,folder,sc)
        cfg=read(folder/"config.json")
        sc=resolve(cfg["afd"]["config"])
        if cfg["input_id"]!=s.signature or cfg["scenario_id"]!=sc.id or (
                sha(folder/"static.npz")!=read(folder/"checksums.json")["static.npz"]):
            raise ValueError(prefix+" 静态起点不匹配")
        lib=Library(s,sc,folder)
        lib.diagnostic(root)
        group_matrix(lib,root,prefix,primary=prefix.startswith("E-"))
    return prefix


def collect_events():
    rows=[]
    for folder in sorted(EVENT.glob("*/*/event.json")):
        item=read(folder)
        if item["lead"]>0:
            from .event_audit import first_prevention
            decisions=pd.read_csv(folder.with_name("decisions.csv"),converters={"sample_s":float,"observed":float,"decision_input":float})
            batches=pd.read_csv(folder.with_name("batches.csv"),converters={"leave_s":lambda v:float(v) if v else None})
            first=first_prevention(decisions.to_dict("records"),batches.to_dict("records"),
                                   item["strategy"],item["reserve"])
            if item["first_preventive_s"]!=first:
                item["first_preventive_s"]=first
                write_json(folder,item)
                csv_out(folder.with_name("event_summary.csv"),[item])
        rows.append(item)
    if len({r["experiment"] for r in rows})!=len(rows):
        raise ValueError("动态试验编号重复")
    df=pd.DataFrame(rows)
    for group in sorted(EVENT.iterdir()):
        if group.is_dir():
            keys=[d.parent.name for d in group.glob("*/event.json")]
            if keys:
                csv_out(group/"event_summary.csv",df[df.experiment.isin(keys)])
    csv_out(OUT/"event_summary.csv",df)
    folders={folder.parent.name:folder.parent for folder in EVENT.glob("*/*/event.json")}
    csv_out(OUT/"inventory.csv",pd.concat([pd.read_csv(d/"inventory.csv") for d in folders.values()]))
    csv_out(OUT/"event_grids.csv",pd.concat([pd.read_csv(d/"event_grids.csv") for d in folders.values()]))
    for filename in ("timeline.csv","decisions.csv","batches.csv","actions_by_sector.csv","mirror_actions.csv.gz"):
        frames=[pd.read_csv(folders[row["experiment"]]/filename) for row in rows if row["detail"]]
        frames=[df for df in frames if len(df)]
        if frames:
            csv_out(OUT/filename,pd.concat(frames,ignore_index=True))
    results=[]
    for series,part in df[df.category.isin(["latency","reserve"])].groupby("series"):
        first=part.iloc[0]
        rows=part.to_dict("records")
        ranges=tested_intervals(rows)
        results.append(dict(series=series,scenario=first.scenario,scenario_id=first.scenario_id,
            initial_id=first.initial_id,strategy=first.strategy,phase=first.phase,ramp=first.ramp,
            reserve=first.reserve,modifier=first.modifier,points=len(rows),
            tested_delays_s="|".join(map(str,sorted(part.delay.to_list()))),
            passed_delays_s="|".join(map(str,sorted(part.loc[part.passed,"delay"].to_list()))),
            result="none" if not ranges else ("monotonic" if len(ranges)==1 and
                                              ranges[0]["below_fail"] is None else "nonmonotonic"),
            brackets=json.dumps(ranges),max_tested_pass_s=max((r["last"] for r in ranges),default=None),
            adjacent_fail_s=ranges[-1]["above_fail"] if ranges else None,notice=CAPTION))
    csv_out(OUT/"delay_windows.csv",results)
    csv_out(OUT/"time_convergence.csv",df[df.category=="convergence"])
    print("events",len(df),"passed",df.passed.sum(),flush=True)
    return df


def run_events(workers):
    EVENT.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=max(1,min(workers,8))) as pool:
        for key_done in pool.map(run_series,event_sets()):
            print("complete",key_done,flush=True)
    collect_events()


if __name__=="__main__":
    run_events(4)
