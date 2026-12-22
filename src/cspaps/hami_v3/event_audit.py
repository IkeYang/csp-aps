"""Independent audit of the executed endpoints and every inter-event integration step."""
from __future__ import annotations
from dataclasses import asdict
import time

from numba import njit
import numpy as np
import pandas as pd

from cspaps.hami import SALT_OUTLET_DESIGN_C
from .common import MASS, NOTE, NAMES, GRIDS, means, location, key
from .event_library import WINDOW, members
from .afd import ALL
from .transient import EventClock


def duration(t, y):
    """Union of positive intervals, interpolating each channel independently.

    Per continuous step each affine channel can occupy a prefix, a suffix,
    or the entire step. Repeated timestamps denote instantaneous changes.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    if y.ndim < 1 or y.shape[0] != len(t) or np.any(np.diff(t) < 0):
        raise ValueError("时轴与超限序列不一致")
    if len(t) < 2 or y.size == 0:
        return 0., None, None
    y = y.reshape(len(t), -1)
    v, w = y[:-1], y[1:]
    finite = np.isfinite(v) & np.isfinite(w)
    crossing = finite & ((v > 0) != (w > 0))
    root = np.divide(v, v - w, out=np.zeros_like(v), where=crossing)
    prefix = np.where(finite & (v > 0), np.where(w > 0, 1., root), 0.).max(axis=1)
    suffix = np.where(finite & (w > 0), np.where(v > 0, 1., 1. - root), 0.).max(axis=1)
    dt = np.diff(t)
    return interval_union(t[1:], dt, dt * prefix, dt * suffix)


@njit(cache=True)
def supports(low,high,shape,panels,check,dlo,dhi):
    """Exact dominance test in each panel over x∈[0,1] and multiplier d∈[dlo,dhi].

    q, q/shape and q-C are affine in x and/or d within the panel. A point
    dominated at all corners by the same point can never be a maximiser.
    Any potentially violating cell is retained for the duration audit.
    """
    keep=np.zeros(len(low),np.bool_)
    values=np.empty((4,len(low)))
    for mode in range(4):
        maxima=np.full((4,16),-np.inf)
        idx=np.full((4,16),-1)
        corners=4 if mode>=2 else 2
        for i in range(len(low)):
            p=panels[i]
            if mode==1 and shape[i]<=0:
                continue
            for j in range(corners):
                v=low[i] if j%2==0 else high[i]
                if mode==1:
                    v/=shape[i]
                if mode>=2:
                    # Raw AFD and the check line can have different minimum-margin cells.
                    v-=shape[i]*(check if mode==2 else 1.)*(dlo if j<2 else dhi)
                values[j,i]=v
                if v>maxima[j,p]:
                    maxima[j,p]=v
                    idx[j,p]=i
        for i in range(len(low)):
            if keep[i] or (mode==1 and shape[i]<=0):
                continue
            p=panels[i]
            dominated=False
            for j in range(corners):
                k=idx[j,p]
                if k==i or k<0:
                    continue
                dominated=True
                for j2 in range(corners):
                    if values[j2,i]>values[j2,k]:
                        dominated=False
                        break
                if dominated:
                    break
            if not dominated or (mode==2 and max(low[i],high[i])>shape[i]*check*dlo):
                keep[i]=True
        for i in range(corners):
            for p in range(16):
                if idx[i,p]>=0:
                    keep[idx[i,p]]=True
    return np.flatnonzero(keep)


@njit(cache=True)
def evaluate_cells(ts,x,dt,corr,low,high,shape,panels,ids,work,check,total,total_raw):
    n=len(ts)
    result=np.full((n,8),-np.inf)
    idx=np.full((n,5),-1)
    # Union of all time intervals per step. Each cell's excess is
    # piecewise linear, so the union is a prefix and/or suffix per step.
    prefix=np.zeros((2,n))
    suffix=np.zeros((2,n))
    for i in ids:
        panel=panels[i]
        previous=0.
        previous_raw=0.
        for k in range(n):
            q=low[i]+(high[i]-low[i])*x[k] if x[k]!=1. else high[i]
            if q>result[k,0]:
                result[k,0]=q
                idx[k,0]=i
            limit=shape[i]*corr[k,panel]
            if not math_isfinite(limit):
                previous=previous_raw=np.nan
                continue
            if limit>0 and q/limit>result[k,1]:
                result[k,1]=q/limit
                result[k,4]=limit
                result[k,5]=q
                idx[k,1]=i
            excess=q-check*limit
            raw=q-limit
            if excess>result[k,2]:
                result[k,2]=excess
                result[k,6]=limit
                result[k,7]=q
                idx[k,2]=i
            if raw>result[k,3]:
                result[k,3]=raw
                idx[k,3]=i
            if q>work*limit:
                idx[k,4]=i
            if k>0 and dt[k]>0 and math_isfinite(previous):
                for threshold in range(2):
                    a,b=(previous,excess) if threshold==0 else (previous_raw,raw)
                    if a<=0 and b<=0:
                        continue
                    if a>0:
                        length=dt[k] if b>0 else dt[k]*a/(a-b)
                        prefix[threshold,k]=max(prefix[threshold,k],length)
                    else:
                        length=dt[k]*b/(b-a)
                        suffix[threshold,k]=max(suffix[threshold,k],length)
                    if threshold==0:
                        total[i]+=length
                    else:
                        total_raw[i]+=length
            previous=excess
            previous_raw=raw
    return result,idx,prefix,suffix


@njit(cache=True)
def math_isfinite(v):
    return np.isfinite(v)


def locate(s,j,k):
    return dict(grid="×".join(map(str,GRIDS[j])),**location(s.grids[j],int(k)))


def interval_union(ts,dt,prefix,suffix):
    occupied=np.minimum(dt,prefix+suffix)
    valid=np.flatnonzero(occupied>0)
    if not len(valid):
        return 0.,None,None
    i,j=valid[0],valid[-1]
    start=ts[i]-(dt[i] if prefix[i]>0 else suffix[i])
    end=ts[j]-(0. if suffix[j]>0 else dt[j]-prefix[j])
    return float(occupied.sum()),float(start),float(end)


def optical_audit(lib,fields,ts,x,num,corr):
    sc=lib.sc
    t=sc.cfg["thermal"]
    lo,hi=(1.,1.) if sc.modifier=="off_fixed" else (
        (1-t["a"])*(1-t["b"]*(1-t["r_min"])),max(1.,1-t["b"]*(1-t["r_max"])))
    lo=min(lo,1.)
    length=len(ts)
    dt=np.r_[0.,np.diff(ts)]
    matrix=np.full((3,length,8),-np.inf)
    ids=np.full((3,length,5),-1,int)
    prefix,suffix=np.zeros((2,length)),np.zeros((2,length))
    duration_check=[np.zeros(len(g.panel)) for g in lib.s.grids]
    duration_raw=[d.copy() for d in duration_check]
    for number,field in fields.items():
        rows=np.flatnonzero(num==number)
        if not len(rows):
            continue
        # Breaks across distinct physical states are never interpolated.
        d=dt[rows].copy()
        d[0]=0.
        d[1:][np.diff(rows)>1]=0.
        if field.support is None:
            field.support=[supports(*pair,shape,g.panel,sc.check,lo,hi)
                           for pair,shape,g in zip(field.flux,lib.shape,lib.s.grids)]
        for j,g in enumerate(lib.s.grids):
            res,where,begin,end=evaluate_cells(ts[rows],x[rows],d,corr[rows],*field.flux[j],
                                               lib.shape[j],g.panel,field.support[j],sc.work,sc.check,
                                               duration_check[j],duration_raw[j])
            matrix[j,rows]=res
            ids[j,rows]=where
            prefix[:,rows]=np.maximum(prefix[:,rows],begin)
            suffix[:,rows]=np.maximum(suffix[:,rows],end)
    max_values=matrix.max(axis=0)
    peak_grid=matrix.argmax(axis=0)
    peak_cells=np.take_along_axis(ids[:,:,:4],peak_grid[None,:,:4],axis=0)[0]
    row=np.arange(length)
    ratio_grid=peak_grid[:,1]
    margin_grid=peak_grid[:,2]
    valid=np.isfinite(corr).all(axis=1)
    # A gap in one panel invalidates a global pass, but it must not hide
    # an observed violation on another panel. Preserve the two judgements.
    check_seen=max_values[:,2]>0
    raw_seen=max_values[:,3]>0
    valid_ratio=np.where(np.isfinite(max_values[:,1]),max_values[:,1]/sc.check,np.nan)
    valid_left=np.where(np.isfinite(max_values[:,2]),-max_values[:,2],np.nan)
    for col in [1,2,3]:
        max_values[~valid,col]=np.nan
    max_values[~np.isfinite(max_values)]=np.nan
    timeline=dict(peak_kw=max_values[:,0],max_afd=max_values[:,1],
                  max_check=max_values[:,1]/sc.check,max_work=max_values[:,1]/sc.work,
                  min_left=-max_values[:,2],raw_left=-max_values[:,3],domain=valid,
                  work_over=(ids[:,:,4]>=0).any(axis=0),
                  check_over=check_seen,raw_over=raw_seen,
                  known_max_check=valid_ratio,known_min_left=valid_left,
                  limiting_L=matrix[ratio_grid,row,4],limiting_q=matrix[ratio_grid,row,5],
                  tight_L=matrix[margin_grid,row,6],tight_q=matrix[margin_grid,row,7])
    summary={}
    for i,label in enumerate(["q","ratio","tight","raw"]):
        good=np.isfinite(max_values[:,i])
        k=int(np.argmax(np.where(good,max_values[:,i],-np.inf)))
        if good.any():
            summary.update({label+"_"+name:v for name,v in
                            locate(lib.s,int(peak_grid[k,i]),peak_cells[k,i]).items()})
            summary[label+"_time_s"]=float(ts[k])
        timeline[label+"_cell"]=peak_cells[:,i]
        timeline[label+"_mesh"]=peak_grid[:,i]
    grids=[]
    for j in range(3):
        entry=dict(grid="×".join(map(str,GRIDS[j])))
        for col,label in enumerate(["q","ratio","excess","raw_excess"]):
            chosen=np.where(valid if col else np.ones(length,bool),matrix[j,:,col],-np.inf)
            k=chosen.argmax()
            if np.isfinite(chosen[k]):
                entry.update({label+"_"+name:v for name,v in location(lib.s.grids[j],ids[j,k,col]).items()})
                entry[label]=chosen[k]
                entry[label+"_sec"]=ts[k]
        grids.append(entry)
        timeline["peak_kw_"+str(j)]=matrix[j,:,0]
        timeline["check_ratio_"+str(j)]=np.where(valid,matrix[j,:,1]/sc.check,np.nan)
        timeline["left_"+str(j)]=np.where(valid,-matrix[j,:,2],np.nan)
    for u,(prefix_name,slots) in enumerate([("",duration_check),("raw_",duration_raw)]):
        over,first,last=interval_union(ts,dt,prefix[u],suffix[u])
        j=int(np.argmax([d.max() for d in slots]))
        k=int(np.argmax(slots[j]))
        summary.update({prefix_name+"over_s":over,prefix_name+"first_over_s":first,
                        prefix_name+"last_over_s":last,prefix_name+"worst_cell_s":float(slots[j][k])})
        if over>0:
            summary.update({prefix_name+"longest_"+name:v for name,v in locate(lib.s,j,k).items()})
        if slots[j][k]>over+1.e-7:
            raise ArithmeticError("网格越线时长大于全场并集")
    for col,name in enumerate(["peak_kw","max_afd","max_check","max_work","min_left"]):
        values=timeline[name]
        summary[name]=((np.nanmin if name=="min_left" else np.nanmax)(values)
                       if np.any(np.isfinite(values)) else None)
    summary["known_over_during_invalid"]=bool((check_seen & ~valid).any())
    summary["known_raw_during_invalid"]=bool((raw_seen & ~valid).any())
    summary["invalid_s"]=float(dt[1:][~(valid[1:]&valid[:-1])].sum())
    return summary,timeline,grids


def integrate_power(t,p):
    return float(np.dot(np.diff(t),.5*(p[1:]+p[:-1]))/3600)


def thermal_audit(run,ts,salt,flow,corr):
    tr,lib=run.trial,run.lib
    outlets=salt[:,:,:,-1]
    rows=[]
    for i,mass in enumerate(MASS):
        a=outlets[:,i]
        duration_s,start,until=duration(ts,a-SALT_OUTLET_DESIGN_C)
        row=dict(experiment=run.eid,mass_kg=mass,over_temp_s=duration_s,
                 first_hot_s=start,last_hot_s=until,within_limit=bool(a.max()<=SALT_OUTLET_DESIGN_C),
                 valid_domain=bool(np.isfinite(corr[:,i]).all()))
        for k,branch in enumerate("ab"):
            u=int(np.argmax(a[:,k]))
            above,_,_=duration(ts,a[:,k]-SALT_OUTLET_DESIGN_C)
            row.update({"peak_"+branch+"_c":a[u,k],"time_"+branch+"_s":ts[u],
                        "over_"+branch+"_s":above,"min_"+branch+"_c":a[:,k].min(),
                        "end_"+branch+"_c":a[-1,k]})
        rows.append(row)
    duration_s,start,until=duration(ts,outlets-SALT_OUTLET_DESIGN_C)
    # A recovered transient must have passed the peak, with the final minute
    # free of excursions or a reported truncation flag.
    truncated=(outlets[-1].max()>SALT_OUTLET_DESIGN_C or
               np.any(outlets[-1]-outlets[np.searchsorted(ts,ts[-1]-1)]>.05))
    result=dict(over_temp_s=duration_s,first_hot_s=start,last_hot_s=until,
                thermal_recovery_s=until if until is not None and until<ts[-1] else None,
                truncated=bool(truncated),min_outlet_c=outlets.min(),
                total_flow_kg=float(np.dot(np.diff(ts),.5*(flow[:-1]+flow[1:]).sum(axis=1))))
    for k,branch in enumerate("ab"):
        u,i=np.unravel_index(outlets[:,:,k].argmax(),outlets[:,:,k].shape)
        result.update({"peak_"+branch+"_c":outlets[u,i,k],"peak_"+branch+"_s":ts[u],
                       "peak_"+branch+"_kg":MASS[i]})
    return result,rows


def first_prevention(ds,moves,strategy,reserve):
    """Count a pre-cloud batch only when its command used a reserve or real lookahead."""
    early={d["cycle"] for d in ds if d["sample_s"]<0 and
           (d["decision_input"]>d["observed"] or (strategy=="D4" and reserve>0))}
    return next((m["leave_s"] for m in moves if m["cycle"] in early and m["executed"]>0),None)


def execution_audit(run):
    moves=run.movements
    ds=run.decisions
    detected=next((d for d in ds if d["observed"]>0),{})
    response=[r for r in moves if r["after_cloud"] and r["executed"]>0]
    cmd=[r for r in response if r["cycle"]==response[0]["cycle"]]
    statuses=[d["status"] for d in ds]
    failed=[s for s in statuses if s not in ("selected","hold","unchanged_input",
                                            "busy_hold","unchanged_optimum")]
    peak_count=0
    for r in moves:
        t=r["turn_start_s"]
        peak_count=max(peak_count,sum(m["executed"]+m["refused"] for m in moves if
            m["turn_start_s"]==t or (m["turn_start_s"]<t and m["leave_s"] is not None and m["leave_s"]>t)))
    data=dict(first_detect_s=detected.get("sample_s"),data_arrival_s=detected.get("arrived_s"),
              pump_start_s=run.first_pump,first_effective_s=cmd[0]["leave_s"] if cmd else None,
              last_batch_s=cmd[-1]["arrival_s"] if cmd else None,
              first_preventive_s=first_prevention(ds,moves,run.trial.strategy,run.trial.reserve),
              first_cloud_period_action_s=next((m["leave_s"] for m in moves if not m["after_cloud"]),None),
              actions=int(run.movecount.sum()),repeated=int(np.maximum(run.movecount-1,0).sum()),
              aim_travel_m=float(run.distance.sum()),max_concurrent=peak_count,
              added=run.by_sector[:,0].sum(),removed=run.by_sector[:,1].sum(),moved=run.by_sector[:,2].sum(),
              solve_s=sum(d["solve_s"] for d in ds),verify_s=sum(d["verify_s"] for d in ds),
              timeouts=sum(s.startswith("timeout") for s in statuses),
              busy_cycles=statuses.count("busy_hold"),failed_cycles=len(failed),
              first_failure=failed[0] if failed else "",missing_ack=run.ack_missing,
              refused=sum(r["refused"] for r in moves),unfinished=run.pending,
              solve_max_s=max(d["solve_s"] for d in ds),verify_max_s=max(d["verify_s"] for d in ds))
    data["from_detection_s"]=(cmd[0]["leave_s"]-detected["sample_s"] if cmd and detected else None)
    return data


def audit_run(run):
    lib,tr=run.lib,run.trial
    sc=lib.sc
    segments=run.segments
    ts=np.concatenate([v.times for v in segments])
    x=np.concatenate([v.x for v in segments])
    salt=np.concatenate([v.salt for v in segments])
    flow=np.concatenate([v.flow for v in segments])
    num=np.concatenate([np.full(len(v.x),v.optical.number,int) for v in segments])
    p=np.concatenate([v.optical.thermal[0]+v.x[:,None]*(v.optical.thermal[1]-v.optical.thermal[0])
                      for v in segments])
    requested=np.concatenate([np.broadcast_to(v.requested,(len(v.x),2)) for v in segments])
    if np.any(np.diff(ts)<0) or ts[0]!=WINDOW[0] or ts[-1]!=run.stop_s:
        raise ArithmeticError("事件时间轴缺帧")
    all_corr,_=sc.correction_array(means(salt),flow[:,None,:])
    corr=all_corr.min(axis=1)
    summary,columns,grid=optical_audit(lib,run.frames,ts,x,num,corr)
    thermal,masses=thermal_audit(run,ts,salt,flow,all_corr)
    summary.update(thermal,**execution_audit(run))
    power=p.sum(axis=1)
    summary.update(experiment=run.eid,scenario=sc.code,scenario_id=sc.id,source=sc.cfg["source"],
                   version=sc.cfg["preset_version"],initial=sc.cfg["initial_state"],
                   input_id=lib.s.signature,static_source=lib.record.name,
                   modifier=sc.modifier,**asdict(tr),panel=ALL[lib.target],
                   permission="|".join(ALL[p] for p in members(lib.target,lib.permission)),
                   library_id=lib.id,initial_id=(key(lib.static_mask,lib.pose,lib.static_temp,lib.static_flow,lib.s.vector,
                       np.ones_like(lib.tau)) if tr.clear_start else lib.initial_id),
                   initial_mask=int(run.frames[int(num[0])].on.sum()),
                   mask_id=run.frames[int(num[0])].mask_id,online=run.active.on.sum(),off=(~run.active.on).sum(),
                   plan_id=run.active.identity,final_mask_id=run.active.mask_id,energy_mwh=integrate_power(ts,power),
                   pre_mwh=integrate_power(ts[ts<=0],power[ts<=0]),steps=len(ts),window_s=ts[-1]-ts[0],
                   start_s=ts[0],end_s=ts[-1],pump_a_start=flow[0,0],pump_b_start=flow[0,1],
                   valid_all=bool(columns["domain"].all()),notice=NOTE,
                   transition_model="batched endpoint switch; swept path unverified")
    after_first=np.flatnonzero(columns["check_over"])
    ends=np.flatnonzero(~columns["check_over"] & columns["domain"])
    if len(after_first):
        ends=ends[ends>after_first[0]]
    summary["first_clear_sample_s"]=float(ts[ends[0]]) if len(after_first) and len(ends) else None
    summary["optical_recovery_s"]=(summary["last_over_s"] if summary["last_over_s"] is not None
                                    and summary["last_over_s"]<ts[-1] and bool(columns["domain"][-1]) else None)
    reason=[]
    if columns["check_over"].any():
        reason.append("local_AFD")
    if columns["raw_over"].any():
        reason.append("over_raw")
    if salt[:,:,:,-1].max()>SALT_OUTLET_DESIGN_C:
        reason.append("outlet_temperature")
    if not summary["valid_all"]:
        reason.append("invalid_domain")
    if summary["failed_cycles"]:
        reason.append("timeout" if summary["timeouts"] else "controller_failed")
    if summary["missing_ack"] or summary["refused"] or summary["unfinished"]:
        reason.append("execution_incomplete")
    if summary["truncated"]:
        reason.append("truncated")
    summary["passed"]=not reason
    summary["reason"]="|".join(reason) or "pass"
    first=summary["first_over_s"]
    effective=summary["first_effective_s"]
    summary["too_late"]=bool(first is not None and first>=0 and (effective is None or first<effective))
    summary["initial_over"]=bool(columns["check_over"][0])
    begin=np.r_[True,np.diff(ts)==0]
    end=np.r_[np.diff(ts)==0,True]
    data=dict(experiment=run.eid,scenario_id=sc.id,time_s=ts,side=np.where(begin,"after",
        np.where(end,"before","sample")),recovery=x,target_dni=lib.s.dni*(lib.target_tau+x*(1-lib.target_tau)),
        plan=[run.frames[i].identity for i in num],state_index=num,power_mw=power,
        online=[run.frames[i].on.sum() for i in num],flow_a=flow[:,0],flow_b=flow[:,1],
        requested_a=requested[:,0],requested_b=requested[:,1],peak_a_c=salt[:,:,0,-1].max(axis=1),
        peak_b_c=salt[:,:,1,-1].max(axis=1),**columns)
    for i,mass in enumerate(MASS):
        for k,branch in enumerate("ab"):
            data[f"outlet_{branch}_{int(mass)}"]=salt[:,i,k,-1]
    for k,name in enumerate(ALL):
        data["multiplier_"+name]=corr[:,k]
        data["power_"+name]=p[:,k]
    timeline=pd.DataFrame(data).replace([np.inf,-np.inf],np.nan)
    return dict(summary=summary,timeline=timeline,masses=masses,grids=grid,salt=salt,corr=corr,heat=p,
                run=run,all_corr=all_corr)


def experiment(lib,tr,eid,detail=False,latencies=None):
    start=time.perf_counter()
    result=audit_run(EventClock(lib,tr,eid,detail,latencies).run())
    result["summary"]["elapsed_s"]=time.perf_counter()-start
    return result
