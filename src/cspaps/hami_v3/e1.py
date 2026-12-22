"""Fixed-background E1 comparison: six radial groups vs per-KKS target assignment."""
from __future__ import annotations
from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
import math
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits

from cspaps.hami import (Beams, RATED_FLOW, SALT_OUTLET_DESIGN_C, PATH_INDEX,
                         beams_at, salt_temperatures, branch_caps)
from .common import (OUT, NAMES, NOTE, key, snapshot, heat, csv_out, write_json, location, incident, subset,
                     masked, json_safe, GRIDS)
from .afd import resolve, preset, audit
from .assignment import Assignment, solve, selected, small_test
from .baseline import GRID_NORTH
from .static import verify

E1=OUT/"E1"


@dataclass
class Task:
    eid: str
    scene: str="S3-P0"
    background: str="B00"
    scope: str="all_panels"
    grid_north: bool=False
    dni: float=800.
    time: str="2026-06-21 13:42"


def choose_groups(maps, power, residual, group, ranks, cap_power):
    """The original six fractions and fixed mirror order, repaired at the worst excess."""
    t0=time.perf_counter()
    sums=np.array([maps[group==j].sum(axis=0) for j in range(6)])
    lp=linprog(-np.bincount(group,weights=power,minlength=6),
               A_ub=sums.T,b_ub=residual,bounds=(0,1),method="highs")
    if not lp.success:
        raise RuntimeError("group LP failed: "+lp.message)
    sizes=np.bincount(group,minlength=6)
    counts=np.floor(lp.x*sizes+1.e-7).astype(int)
    active=ranks<counts[group]
    start=active.copy()
    for it in range(18):
        excess=maps[active].sum(axis=0)-residual
        if excess.max()<=1.e-8:
            return Assignment(np.where(active,0,-1),float(power[active].sum()),float("nan"),
                              "group_repaired",it,time.perf_counter()-t0),start
        if it==17:
            raise RuntimeError("repair_limit")
        # Match the legacy trim: one local maximum per panel, descending contribution.
        if np.any(excess[:-2]>1.e-8):
            ids=[np.flatnonzero((cap_power==p)&(excess[:-2]>1.e-8)) for p in range(16)]
            cells=[idx[np.argmax(excess[idx])] for idx in ids if len(idx)]
            for c in cells:
                col=maps[:,c]*active
                left=col.sum()-residual[c]
                if left>0:
                    order=np.argsort(-col)
                    cut=np.searchsorted(np.cumsum(col[order]),left)+1
                    active[order[:cut]]=False
        else:
            c=-2+np.argmax(excess[-2:])
            gain=sums[group,c]/sizes[group]
            ids=np.flatnonzero(active & (gain>0))
            order=ids[np.argsort(-gain[ids],kind="stable")]
            cut=np.searchsorted(np.cumsum(gain[order]),excess[c]*1.05)+1
            active[order[:cut]]=False
    raise RuntimeError("repair_limit")


def repair_by_loss(F, p, cap, on, work, grid_area):
    """Compare the check-line V/P ranking and refill at fixed height, using all active rows."""
    active=on.copy()
    q=F[active].sum(axis=0)
    repairs=0
    while np.any(q>cap+1.e-9) and repairs<len(p):
        optical=np.maximum(0,q[:-2]-cap[:-2])
        if optical.max()>1.e-9:
            gain=np.minimum(F[:,:-2],optical).sum(axis=1)*grid_area
        else:
            gain=1000*np.minimum(F[:,-2:],np.maximum(0,q[-2:]-cap[-2:])).sum(axis=1)
        score=np.divide(gain,1000*p,out=np.zeros(len(p)),where=(p>0)&active)
        if score.max()<=0:
            raise RuntimeError("no_positive_release")
        i=int(score.argmax())
        q-=F[i]
        active[i]=False
        repairs+=1
    after=active.copy()
    swaps=0
    for i in np.argsort(-p,kind="stable"):
        if active[i] or p[i]<=0:
            continue
        if np.all(q+F[i]<=cap):
            q+=F[i]
            active[i]=True
            continue
        pool=np.flatnonzero(active & (p<p[i]-1.e-10))
        binding=q+F[i]-cap
        idx=np.flatnonzero(binding>0)
        if len(pool) and len(idx):
            can=pool[np.all(F[np.ix_(pool,idx)]>=binding[idx],axis=1)]
            if len(can):
                old=can[p[can].argmin()]
                q+=F[i]-F[old]
                active[old],active[i]=False,True
                swaps+=1
    return after,active,repairs,swaps


def setup(s,task,sc,folder):
    pose=s.pose.copy()
    on=s.mask[0].copy()
    if task.background in ("all_off","neighbors"):
        on &= np.isin(s.sector,[1,15]) if task.background=="neighbors" else False
    elif task.background!="B00":
        path=OUT/"static"/task.background/"static.npz"
        with np.load(path) as raw:
            on=raw["on"].copy()
            # Keep E1's azimuth and all seven heights identical across backgrounds.
            pose[1:]=raw["pose"][1:]
    control=s.sector==0
    if task.grid_north:
        x,y=s.model.field.xyz[:,:2].T
        control=((np.degrees(np.arctan2(x,y))-GRID_NORTH)%360)<22.5
    idx=np.flatnonzero(control & s.available)
    on[control]=False
    if np.any(on&~s.available):
        raise ValueError("固定背景包含不可用镜")
    fixed=s.beams(pose)
    q0=[]
    limits=[]
    for g in s.grids:
        q0.append(incident(fixed,g,on))
        limits.append(sc.grid(g,s.model.rec))
    data=dict(experiment=task.eid,scenario=sc.code,scenario_id=sc.id,input_id=s.signature,
              background=task.background,background_id=key(on,pose),effective_scope="|".join(sc.panels),
              e1_count=len(idx),background_online=int(on.sum()),az_deg=pose[0,0],
              coordinate="grid" if task.grid_north else "true",dni=s.dni,time=s.start.isoformat(),
              optical_only=task.background in ("all_off","neighbors"),notice=NOTE)
    checks=[dict(grid="×".join(map(str,g.shape[::-1])),**audit(q,l,sc,g))
            for q,l,g in zip(q0,limits,s.grids)]
    csv_out(folder/"background.csv",checks)
    write_json(folder/"input.json",dict(**data,scenario_detail=sc.info,pose=pose,grids=GRIDS,
               decisions=dict(aim="E1",dispatch="E1",verify="all panels"),max_s_per_lp=18.,iterations=35))
    np.savez_compressed(folder/"background.npz",mask=on,pose=pose,ids=s.model.field.ids,control=control)
    reason=""
    if not all(c["check_pass"] for c in checks):
        reason="background_over_check"
    elif not checks[0]["work_pass"]:
        reason="background_over_work"
    elif np.any(heat(q0[0],s.grids[0])[PATH_INDEX].sum(axis=1)>branch_caps(RATED_FLOW)):
        reason="background_over_branch"
    return data,reason,idx,fixed,on,q0,limits


def responses(s,idx,folder,limits,q0):
    g=s.grids[0]
    z0=s.model.rec.center[2]
    z=np.sort(np.r_[z0+np.array([-6.,-2.,0.,2.,4.,6.]),s.pose[0,1]])
    if len(np.unique(z))!=7 or z[0]<s.model.rec.bottom or z[-1]>s.model.rec.top:
        raise ValueError("七点候选无效")
    a=np.full(len(idx),s.pose[0,0])
    ag=np.radians(a)
    normal=np.column_stack((np.sin(ag),np.cos(ag),np.zeros(len(a))))
    maps=np.empty((len(idx),7,len(g.panel)))
    valid=np.empty((len(idx),7),bool)
    beams=[]
    for k,h in enumerate(z):
        b=beams_at(s.model.case,s.model.field.xyz[idx],a,np.full(len(a),h),s.vector,s.dni)
        valid[:,k]=((b.t*normal).sum(axis=1)<0)&(b.power>0)
        b=masked(b,valid[:,k])
        beams.append(b)
        maps[:,k]=b.grouped(g,np.arange(len(idx)),len(idx))/1000
    csv_out(folder/"candidates.csv",dict(id=np.repeat(s.model.field.ids[idx],7),kks=np.repeat(s.kks[idx],7),
             k=np.tile(np.arange(7),len(idx)),height_m=np.tile(z,len(idx)),offset_m=np.tile(z-z0,len(idx)),
             azimuth_deg=np.repeat(a,7),visible=valid.ravel()))
    # Optimize with all rows that could possibly bind. Rows removed by this
    # envelope provably fit even if each mirror chooses its worst height there.
    work,check=limits
    raw=work-q0
    keep=maps.max(axis=1).sum(axis=0)>=raw-1.e-8
    q0heat=heat(q0,g)
    ng=(maps*g.alpha.reshape(1,1,-1)).reshape(len(idx),7,g.shape[0],16,-1).sum(axis=(2,4))
    branch=(ng* (g.cell_area/1000))[:,:,PATH_INDEX].sum(axis=3)
    p=branch.sum(axis=2)
    caps=branch_caps(RATED_FLOW)-q0heat[PATH_INDEX].sum(axis=1)
    F=np.concatenate((maps[:,:,keep],branch),axis=2)
    cap=np.r_[raw[keep],caps]
    check_cap=np.r_[(check-q0)[keep],caps]
    return z,beams,F,p,cap,check_cap,g.panel[keep],q0heat.sum()


def assignment_beams(fixed,on,choices,idx,beams):
    active=on.copy()
    b=Beams(fixed.aim.copy(),fixed.t.copy(),fixed.sigma.copy(),fixed.power.copy())
    for k,cand in enumerate(beams):
        where=choices==k
        j=idx[where]
        active[j]=True
        b.aim[j],b.t[j],b.power[j],b.sigma[j]=cand.aim[where],cand.t[where],cand.power[where],cand.sigma[where]
    return b,active


def reduce_problem(F,p,cap,allowed,initial=None):
    indices=np.asarray(allowed,dtype=int)
    mat=F[:,indices,:]
    P=p[:,indices]
    active=mat.max(axis=1).sum(axis=0)>=cap-1.e-9
    warm=None
    if initial is not None:
        lut={old:j for j,old in enumerate(indices)}
        warm=np.array([lut.get(old,-1) for old in initial])
    result=solve(np.ascontiguousarray(mat[:,:,active]),P,cap[active],warm)
    result.choice=np.where(result.choice>=0,indices[result.choice],-1)
    return result

def run_task(task):
    with threadpool_limits(limits=1):
        return compute_task(task)


def compute_task(task):
    start=time.perf_counter()
    folder=E1/task.eid
    folder.mkdir(parents=True,exist_ok=True)
    s=snapshot(task.time,task.dni)
    sc=resolve(preset(task.scene,scope=task.scope))
    if (folder/"result.json").exists():
        original=json.loads((folder/"input.json").read_text(encoding="utf8"))
        if (original["input_id"]!=s.signature or original["scenario_id"]!=sc.id or
                original["coordinate"]!=("grid" if task.grid_north else "true") or
                original["background"]!=task.background):
            raise ValueError("E1 试验编号已被其他背景或工况占用")
        return json.loads((folder/"result.json").read_text(encoding="utf8"))
    data,reason,idx,fixed,on,q0,limits=setup(s,task,sc,folder)
    if reason:
        rows=[dict(**data,method=method,feasible=False,reason=reason,
                   stop="background_precheck",elapsed_s=time.perf_counter()-start)
              for method in ("G","H1","H2","H7")]
        write_json(folder/"result.json",rows)
        print(task.eid,reason,flush=True)
        return rows
    z,beams,F,p,cap,check_cap,panel,bg=responses(s,idx,folder,
                                 (limits[0]*sc.work,limits[0]*sc.check),q0[0])
    if task.grid_north:
        priority=(s.model.field.ids[idx].astype(np.uint64)*2654435761)%(2**32)
        group=np.zeros(len(idx),int)
        ranks=group.copy()
        for j,sub in enumerate(np.array_split(np.argsort(np.linalg.norm(s.model.field.xyz[idx,:2],axis=1)),6)):
            group[sub]=j
            ranks[sub[np.argsort(priority[sub])]]=np.arange(len(sub))
    else:
        group=s.model.group[idx]%6
        ranks=s.model.ranks[idx]
    solutions={kind:[] for kind in ("G","H1","H2","H7")}
    rows,details,repairs=[],[],[]
    def add(method,allowed,r):
        solutions[method].append(r)
        use,powr=selected(r.choice,F,p)
        assert abs(powr-r.power)<1.e-7 and np.all(use<=cap+1.e-7)
        details.append(dict(method=method,allowed="|".join(str(k) for k in allowed),
                 power_mw=bg+r.power,upper_mw=bg+r.bound,online=(r.choice>=0).sum(),
                 elapsed_s=r.elapsed,stop=r.status,rounds=r.rounds,plan_id=key(r.choice)))
    for k in range(7):
        g,start_mask=choose_groups(F[:,k],p[:,k],cap,group,ranks,panel)
        g.choice[g.choice>=0]=k
        add("G",[k],g)
        h=reduce_problem(F,p,cap,[k],g.choice)
        add("H1",[k],h)
        # Separate diagnostic: start all available E1 mirrors at this height.
        # V uses the check line. G/H themselves retain the stricter operating budget.
        if task.eid=="E1-B00":
            all_on=p[:,k]>0
            rem,refill,nrep,nswap=repair_by_loss(F[:,k],p[:,k],check_cap,all_on,cap,s.grids[0].cell_area)
            for label,mask in (("legacy_rounded",start_mask),("legacy_repaired",g.choice>=0),
                               ("excess_per_kw",rem),("swap_refill",refill)):
                usage=F[mask,k].sum(axis=0)
                repairs.append(dict(k=k,z=z[k],method=label,online=int(mask.sum()),mw=bg+p[mask,k].sum(),
                                    work_pass=np.all(usage<=cap+1.e-8),check_pass=np.all(usage<=check_cap),
                                    removed_by_V=nrep if label.startswith(("excess","swap")) else None,
                                    swaps=nswap if label=="swap_refill" else None))
    for pair in itertools.combinations(range(7),2):
        warm=max((solutions["H1"][i] for i in pair),key=lambda r:r.power)
        add("H2",pair,reduce_problem(F,p,cap,pair,warm.choice))
    h2=max(solutions["H2"],key=lambda r:r.power)
    add("H7",range(7),reduce_problem(F,p,cap,range(7),h2.choice))
    csv_out(folder/"trials.csv",details)
    if repairs:
        csv_out(folder/"repair.csv",repairs)
    # Recheck each best incumbent from real mirror IDs. Retain a feasible nested
    # warm start if a nominal improvement were to fail on a denser surface.
    fallback=None
    grid_rows=[]
    for method,choices in solutions.items():
        upper=bg+max(x.bound for x in choices) if method!="G" else None
        ranked=sorted(choices,key=lambda r:-r.power)
        if method in ("H2","H7") and fallback is not None:
            ranked=sorted([*ranked,fallback],key=lambda r:-r.power)
        checked=False
        for item in ranked:
            b,active=assignment_beams(fixed,on,item.choice,idx,beams)
            g=s.grids[0]
            q=incident(b,g,active)
            heat_mw=heat(q,g)
            assert abs(heat_mw.sum()-bg-item.power)<1.e-7
            outlets=salt_temperatures(heat_mw,RATED_FLOW)
            checks,fields=verify(s,sc,b,active,outlets,(RATED_FLOW,RATED_FLOW))
            grid_rows.extend([dict(method=method,plan=key(item.choice),**r) for r in checks])
            if all(r["check_pass"] for r in checks) and (outlets[:,-1]<=SALT_OUTLET_DESIGN_C).all():
                checked=True
                if method!="G":
                    fallback=item
                break
        if not checked:
            rows.append(dict(**data,method=method,feasible=False,reason="audit_no_incumbent"))
            continue
        power=bg+item.power
        k=item.choice
        used=np.unique(k[k>=0])
        n_active=int(active.sum())
        extra=checks[2]
        row=dict(**data,method=method,feasible=True,reason="diagnostic" if data["optical_only"] else "pass",
                 power_mw=power,online=n_active,off=s.n-n_active,e1_on=int((k>=0).sum()),
                 e1_off=int((k<0).sum()),height_count=len(used),heights_m="|".join(f"{z[j]:.6f}" for j in used),
                 allocation="|".join(str((k==j).sum()) for j in used),mask_id=key(active),
                 plan_id=key(k,idx,on,z),peak_a_c=outlets[0,-1],peak_b_c=outlets[1,-1],
                 upper_mw=upper,gap_mw=None if upper is None else upper-power,
                 relative_gap=None if upper is None else (upper-power)/max(1.e-12,upper),
                 check_ratio=max(r["check_ratio"] for r in checks),min_left=min(r["left"] for r in checks),
                 hot_panel=extra["check_ratio_panel"],hot_z=extra["check_ratio_z_m"],
                 elapsed_s=sum(r.elapsed for r in choices),stop=item.status,attempts=len(choices),
                 timed_out=sum("timeout" in r.status for r in choices))
        rows.append(row)
        np.savez_compressed(folder/(method+".npz"),choice=k,idx=idx,z=z,mask=active,q=q,outlets=outlets,
                            pose_id=data["background_id"],scenario_id=sc.id)
        csv_out(folder/(method+".csv"),dict(id=s.model.field.ids[idx],kks=s.kks[idx],
                    height_index=k,online=k>=0,az_deg=np.where(k>=0,s.pose[0,0],np.nan),
                    z_m=np.where(k>=0,z[k],np.nan),plan=row["plan_id"],notice=NOTE))
    csv_out(folder/"grids.csv",grid_rows)
    for row in rows:
        row.update(total_s=time.perf_counter()-start)
    write_json(folder/"result.json",rows)
    print(task.eid,[(r["method"],round(r.get("power_mw",-1),5),r.get("e1_off")) for r in rows],flush=True)
    return rows


def tasks():
    result=[Task("E1-B00"), Task("E1-GridN",grid_north=True),Task("E1-dark",background="all_off"),
            Task("E1-adj",background="neighbors"),Task("E1-lowDNI",dni=700.),
            Task("E1-am",time="2026-06-21 11:42"),Task("E1-pm",time="2026-06-21 15:42")]
    for s in (1,2,3,4,5):
        name=f"S{s}-P3"
        result.append(Task("E1-"+name,name))
        result.append(Task("E1-only-"+name,name,scope="E1"))
        result.append(Task("E1-expanded-"+name,name,"B-"+name))
    for p in (1,2,4):
        result.append(Task(f"E1-only-S3-P{p}",f"S3-P{p}",scope="E1"))
    return result


def collect_e1():
    table=[]
    selection=[]
    for folder in sorted(E1.iterdir()):
        if not (folder/"result.json").exists():
            continue
        rows=json.loads((folder/"result.json").read_text(encoding="utf8"))
        prev=None
        for row in rows:
            if row["feasible"] and prev:
                delta=row["power_mw"]-prev["power_mw"]
                row.update(delta_mw=delta,delta_percent=100*delta/prev["power_mw"],
                           fewer_off=prev["off"]-row["off"])
            prev=row if row["feasible"] else None
            table.append(row)
        if not (folder/"trials.csv").exists():
            continue
        df=pd.read_csv(folder/"trials.csv")
        for k in range(7):
            same=df[df.allowed.astype(str)==str(k)].set_index("method")
            selection.append(dict(experiment=folder.name,k=k,G=same.loc["G","power_mw"],
                H1=same.loc["H1","power_mw"],delta_mw=same.loc["H1","power_mw"]-same.loc["G","power_mw"]))
    csv_out(OUT/"static_compare.csv",table)
    csv_out(OUT/"same_height.csv",selection)


def run_e1(workers=4):
    E1.mkdir(exist_ok=True,parents=True)
    csv_out(OUT/"small_mip.csv",small_test())
    run_task(tasks()[0])
    collect_e1()
    with ProcessPoolExecutor(max_workers=max(1,min(workers,8))) as pool:
        list(pool.map(run_task,tasks()[1:]))
    collect_e1()
