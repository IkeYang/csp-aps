"""One execution and export path for the command line and the loopback UI."""
from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .afd import ALL, BOOK, resolve, line_example
from .common import (OUT, ROOT, NOTE, NAMES, key, snapshot, csv_out, write_json,
                     json_safe, sha, means, BRANCH, SERIES_PATHS)
from .static import write_static

RUNS=OUT/"runs"
WEB=ROOT/"src"/"cspaps"/"data"/"hami"
FILES=("summary.json","config.json","grids.csv","curve.csv","mirrors.csv","replay.html",
       "iterations.csv","timeline.csv","mirror_actions.csv.gz","event_summary.csv","grid.csv.gz",
       "dual_check.csv","failure.json","event_iterations.csv","event_grids.csv","decisions.csv",
       "inventory.csv","batches.csv","actions_by_sector.csv","event.json","library.json","result.json")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def scenario_preview(spec,panel="E1",u=.5,state=None):
    sc=resolve(spec)
    index=ALL.index(panel)
    temp=flow=None
    if state is not None and sc.modifier!="off_fixed":
        from .afd import finite
        if not isinstance(state,dict) or set(state)!={"temperature","flow"}:
            raise ValueError("预览需要同时指定屏均盐温和分路流量")
        temp=finite(state["temperature"],"预览盐温")
        flow=finite(state["flow"],"预览分路流量")
    summary=sc.summary(index,temp,flow)
    if summary["base_only"]:
        base=float(sc.shape(index,u))
        sample=dict(limit=base,work=base*sc.work,check=base*sc.check,valid=False,
                    reason="缺少热初态，仅显示未修正空间曲线")
    else:
        sample=sc.query(index,float(u),temp=temp,flow=flow)
        if not sample["valid"]:
            raise ValueError(sample["reason"])
    return dict(**summary,sample=sample,info=sc.info,temperature=temp,flow=flow,
                base=sc.summary(index),scales=[resolve({**sc.cfg,"severity":f"S{i}"}).summary(
                    index,temp,flow)["L"] for i in range(1,6)] if sc.cfg["source"]=="synthetic" else [])


def pack_static(s,folder,sc):
    with np.load(folder/"static.npz") as data:
        g=s.grids[0]
        q,l=data["q0"],data["l0"]
        from .afd import metrics
        stats=metrics(q,l,sc)
        primary=data["per_source"].argmax(axis=0)
        strengths=data["per_source"].max(axis=0)
        summ=read(folder/"summary.json")
        csv_out(folder/"grid.csv.gz",dict(experiment=summ["experiment"],scenario_id=sc.id,
                panel=NAMES[g.panel],azimuth_deg=g.cell_az,z_m=g.cell_z,**stats,
                main_source=np.where(strengths>0,NAMES[primary],""),main_kw_m2=strengths,notice=NOTE))
        record=dict(time=0,q=q,L=l,source=primary,source_kw=strengths,pose=data["pose"],
                    power=summ["power_mw"],online=summ["online"],flows=data["flows"],
                    outlet=data["outlets"],passing=summ.get("static_pass",summ["feasible"]),mask=data["on"].astype(int),
                    block="static",plan=summ["plan_id"])
    return record


def pack_result(s, folder, sc):
    record=pack_static(s,folder,sc)
    bundle=dict(summary=read(folder/"summary.json"),config=read(folder/"config.json"),
                grids=pd.read_csv(folder/"grids.csv").replace({np.nan:None}).to_dict("records"),
                shape=s.grids[0].shape,panels=ALL,
                geometry=dict(bottom=s.model.rec.bottom,height=s.model.rec.height,diameter=s.model.rec.diameter),
                frames=[record],dual=line_example(),kks=s.kks,ids=s.model.field.ids,sector=s.sector,
                coords=s.model.field.xyz,example=sc.summary(0),snapshot=s.signature)
    if (folder/"replay.json").is_file():
        dynamic=read(folder/"replay.json")
        if dynamic["scenario_id"]!=sc.id or dynamic["input_id"]!=s.signature:
            raise ValueError("动态回放与本批限值或镜表不符")
        bundle.update(event=dynamic["summary"],event_grids=dynamic.get("event_grids",[]),
                      decisions=dynamic.get("decisions",[]),batches=dynamic.get("batches",[]),
                      masses=dynamic.get("masses",[]),notice=dynamic.get("notice",NOTE))
        bundle["frames"].extend(dynamic["frames"])
        if (folder/"timeline.csv").is_file():
            trace=pd.read_csv(folder/"timeline.csv",usecols=[
                "time_s","max_check","peak_a_c","peak_b_c","flow_a","flow_b","target_dni","power_mw"])
            bundle["trace"]=trace.rename(columns={"time_s":"time","max_check":"ratio","peak_a_c":"peak_a",
                               "peak_b_c":"peak_b"}).replace({np.nan:None}).to_dict("records")
    return bundle


def page(bundle=None):
    doc=(WEB/"afd.html").read_text(encoding="utf8")
    raw=json.dumps(dict(book=BOOK,panels=ALL,paths=SERIES_PATHS,dual=line_example(),data=bundle,
                        has_report=bundle is None and (OUT/"report.html").exists()),
                   ensure_ascii=False,allow_nan=False,default=json_safe,separators=(",",":")).replace("<","\\u003c")
    return (doc.replace("/*STYLE*/",(WEB/"afd.css").read_text(encoding="utf8"))
            .replace("/*APP*/",(WEB/"afd.js").read_text(encoding="utf8"))
            .replace("/*BOOT*/",raw))


def export(s,folder,sc):
    csv_out(folder/"dual_check.csv",line_example())
    bundle=pack_result(s,folder,sc)
    (folder/"result.json").write_text(json.dumps(bundle,default=json_safe,allow_nan=False,
                                                ensure_ascii=False,separators=(",",":")),encoding="utf8")
    (folder/"replay.html").write_text(page(bundle),encoding="utf8")
    files=sorted(p for p in folder.iterdir() if p.is_file() and p.name!="checksums.json")
    write_json(folder/"checksums.json",{p.name:sha(p) for p in files})


def execute(s, spec, folder, experiment, *, mode="static", panel="E1", options=None, library=None,
            flows=(426.8,426.8), fixed=None, initial=None, reference=None, frozen=None):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    sc=None
    try:
        sc=resolve(spec)
        if mode not in ("static","dynamic") or panel not in ALL:
            raise ValueError("请指定静态或动态，以及有效调度扇区")
        summary=write_static(s,sc,folder,experiment,flows,initial=initial,fixed=fixed,library=library)
        summary.update(mode=mode,panel=panel,reference=reference or ("B00" if sc.cfg["initial_state"]=="fixed_old" else None))
        if summary["reference"] and summary["reference"]!="B00":
            summary.update(method="fixed_reference",candidate="frozen_"+summary["reference"])
        meta=read(folder/"config.json")
        meta.update(reference=summary["reference"],mode=mode,panel=panel)
        write_json(folder/"config.json",meta)
        if mode=="dynamic":
            from .events import ui_event
            result=ui_event(s,sc,folder,panel,options or {},frozen=frozen)
            summary.update(event_mwh=result["energy_mwh"],static_pass=summary["feasible"],
                           feasible=bool(summary["feasible"] and result["passed"]),
                           reason=result["reason"] if summary["feasible"] else "initial_violation",
                           event_status=result)
        summary["elapsed_s"]=time.perf_counter()-start
        write_json(folder/"summary.json",summary)
        export(s,folder,sc)
        return summary
    except Exception as exc:
        import traceback
        failure=dict(experiment=experiment,feasible=False,reason=str(exc),error=type(exc).__name__,
                     mode=mode,scenario=sc.code if sc else "invalid",scenario_id=sc.id if sc else "",
                     elapsed_s=time.perf_counter()-start,input_id=s.signature,notice=NOTE)
        write_json(folder/"failure.json",dict(**failure,request=serializable_request(spec),detail=traceback.format_exc()))
        print(experiment,failure["reason"],flush=True)
        return failure


def serializable_request(request):
    """Retain explicitly invalid values in failure reports without making invalid JSON."""
    if isinstance(request,dict):
        return {k:serializable_request(v) for k,v in request.items()}
    if isinstance(request,(list,tuple)):
        return [serializable_request(v) for v in request]
    if isinstance(request,(float,np.floating)) and not np.isfinite(request):
        return repr(float(request))
    return request


def batch(request,base=RUNS,progress=None):
    if not isinstance(request,dict) or not isinstance(request.get("scenarios"),list):
        raise ValueError("需要场景列表")
    if not 1<=len(request["scenarios"])<=125:
        raise ValueError("批量任务数量限 1 至 125 项")
    extra=set(request)-{"scenarios","time","dni","panel","mode","options","reference"}
    if extra:
        raise ValueError("不支持的字段 "+",".join(sorted(extra)))
    group=datetime.now().strftime("%Y%m%d-%H%M%S-")+uuid4().hex[:6]
    dst=Path(base)/group
    dst.mkdir(exist_ok=False,parents=True)
    write_json(dst/"request.json",serializable_request(request))
    records=[]
    with threadpool_limits(limits=1):
        from .baseline import bootstrap
        bootstrap()
        s=snapshot(request.get("time"),request.get("dni"))
        fixed=frozen=None
        if request.get("reference"):
            source=run_path(request["reference"],base)
            meta=read(source/"summary.json")
            if meta["input_id"]!=s.signature or not (source/"checksums.json").is_file():
                raise ValueError("历史镜单工况不同或不完整")
            if sha(source/"static.npz")!=read(source/"checksums.json")["static.npz"]:
                raise ValueError("历史镜单校验值不一致")
            with np.load(source/"static.npz") as z:
                fixed=z["pose"],z["on"]
                frozen={k:z[k] for k in ("pose","on","outlets","flows")}
            if meta["mode"]=="dynamic" and request.get("mode")=="dynamic":
                if sha(source/"control_library.npz")!=read(source/"checksums.json").get("control_library.npz"):
                    raise ValueError("历史事件初态校验值不一致")
                with np.load(source/"control_library.npz") as z:
                    if not np.array_equal(z["kks"],s.kks):
                        raise ValueError("历史初态KKS不匹配")
                    frozen=dict(pose=z["poses"][0],on=z["masks"][0],outlets=z["initial_temp"],
                                flows=z["initial_flow"])
        for i,spec in enumerate(request["scenarios"],1):
            eid=group+f"-{i:03d}"
            if progress:
                progress(i,len(request["scenarios"]),eid)
            stress=isinstance(spec,dict) and spec.get("initial_state")=="fixed_old"
            row=execute(s,spec,dst/eid,eid,mode=request.get("mode","static"),
                        panel=request.get("panel","E1"),options=request.get("options"),fixed=fixed if stress else None,
                        reference=request.get("reference") if stress else None,frozen=frozen if stress else None)
            records.append(row)
            csv_out(dst/"afd_comparison.csv",[comparison_row(r) for r in records])
            print(eid,row["scenario"],row.get("power_mw"),row["reason"],flush=True)
    return records


def comparison_row(record):
    """Use the full event for dynamic metrics and retain the initial static columns separately."""
    out=dict(record)
    event=out.pop("event_status",None)
    fixed=record.get("initial")=="fixed_old"
    out["comparison_type"]="fixed_plan" if fixed else "reoptimized"
    if event:
        out["comparison_type"]="fixed_initial_stress" if fixed else "independent_replay"
        for k in ("method","power_mw","plan_id","mask_id","online","off","removed","added","peak_a_c",
                  "peak_b_c","hot_panel","hot_z","hot_az","max_check","min_left","check_grid","tight_panel",
                  "solve_s","verify_s","candidate","stop"):
            if k in out:
                out["static_"+k]=out.pop(k)
        out.update({k:v for k,v in event.items() if k not in ("mask_id","reason","elapsed_s")})
        out.update(method=event["strategy"],hot_panel=event.get("ratio_panel"),hot_z=event.get("ratio_z_m"),
                   hot_az=event.get("ratio_az_deg"),check_grid=event.get("ratio_grid"),
                   initial_mask_id=event["mask_id"],mask_id=event.get("final_mask_id"),
                   event_reason=event["reason"])
    return out


def run_path(eid,base=RUNS):
    if not re.fullmatch(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{6}-[0-9]{3}",eid):
        raise ValueError("试验编号不正确")
    return Path(base)/eid.rsplit("-",1)[0]/eid


def history(base=RUNS):
    entries=[]
    for p in sorted(Path(base).glob("*/*/"),reverse=True):
        if (p/"failure.json").exists():
            row=read(p/"failure.json")
            row.pop("detail",None)
            row.pop("request",None)
        elif (p/"checksums.json").is_file():
            row=read(p/"summary.json")
        else:
            continue
        entries.append(row)
    return entries
