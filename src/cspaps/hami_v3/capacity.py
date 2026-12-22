"""Whole-receiver background exclusion tests and cell-level optical attribution."""
from __future__ import annotations
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cspaps import sun
from cspaps.hami import Beams, PATH_INDEX, PANEL_NAMES
from cspaps.optics import image_plane_basis
from .common import (OUT, BASE, NOTE, NAMES, GRIDS, key, incident, heat, masked, subset, location,
                     csv_out, write_json, snapshot, means)
from .afd import ALL, resolve, audit
from .static import sector_maps
from .jobs import read
from .events import EVENT, event_sets, save_test
from .event_library import Library
from .transient import Trial
from .event_audit import experiment

E1=(0,)
NEAR=(0,15,1)
FULL=tuple(range(16))


def old_moments(s):
    with np.load(BASE/"replay.npz") as saved:
        mask=np.unpackbits(saved["masks"][:,1],axis=1,count=s.n).astype(bool)
    df=pd.read_csv(BASE/"dynamic.csv",converters={k:float for k in ("azimuth_deg","z_m","sun_el_deg",
                "sun_az_deg","sky_dni_w_m2","cloud_x","cloud_y","flow_a_kg_s","flow_b_kg_s")})
    return df,mask


def old_beam(s,df,i,pose_idx=None):
    row=df.loc[i]
    aim=df.loc[i if pose_idx is None else pose_idx]
    pose=s.pose.copy()
    pose[ALL.index(aim.panel)]=aim.azimuth_deg,aim.z_m
    dni=np.full(s.n,row.sky_dni_w_m2)
    if row.cloud_active:
        d=np.linalg.norm(s.model.field.xyz[:,:2]-[row.cloud_x,row.cloud_y],axis=1)
        w=np.clip(.5+(row.cloud_radius-d)/row.cloud_edge,0.,1.)
        dni*=1.-(1.-row.cloud_transmittance)*w*w*(3.-2.*w)
    v=sun.sun_vector(row.sun_el_deg,row.sun_az_deg)
    return s.beams(pose,v,dni),pose,v,dni


def footprints(beams,points,normals):
    """Double precision direct evaluation. R × P, in kW/m²."""
    u,v=image_plane_basis(beams.t)
    a=u@points.T-(beams.aim*u).sum(axis=1)[:,None]
    z=v@points.T-(beams.aim*v).sum(axis=1)[:,None]
    cosine=np.clip(-beams.t@normals.T,0.,1.)
    inv=.5/beams.sigma[:,None]**2
    return np.exp(-(a*a+z*z)*inv)*cosine*beams.power[:,None]*inv/(1000*np.pi)


def powers(s,eid,maps,grid):
    matrix=np.array([np.bincount(grid.panel,weights=q,minlength=16)*grid.cell_area for q in maps])
    rows=[]
    for title,m in [("intercept_kw",matrix),("source_to_panel",normalise(matrix,1)),
                    ("panel_from_source",normalise(matrix,0))]:
        csv_out(OUT/"matrices"/(eid+"-"+title+".csv"),
                pd.DataFrame(m,columns=NAMES).assign(sector=NAMES,experiment=eid,metric=title))
    for i in range(16):
        for j in range(16):
            rows.append(dict(experiment=eid,source=ALL[i],panel=ALL[j],intercept_kw=matrix[i,j],
                        destination=matrix[i,j]/matrix[i].sum() if matrix[i].sum()>0 else None,
                        origin=matrix[i,j]/matrix[:,j].sum() if matrix[:,j].sum()>0 else None,
                        route="A" if j in PATH_INDEX[0] else "B",notice=NOTE))
    return rows


def normalise(matrix,axis):
    den=matrix.sum(axis=axis,keepdims=True)
    return np.divide(matrix,den,out=np.full_like(matrix,np.nan),where=den>0)


def cells(s,eid,sc,beam,mask,maps,limits,j):
    grid=s.grids[j]
    q=maps.sum(axis=0)
    stats=audit(q,limits,sc,grid)
    rows=[]
    details=[]
    for item in ("q","check_ratio","left"):
        if stats[item] is None:
            continue
        k=int(stats[item+"_cell"])
        need=max(0.,float(q[k]-sc.check*limits[k]))
        contrib=footprints(masked(beam,mask),grid.points[[k]],grid.normals[[k]])[:,0]
        resid=contrib.sum()-q[k]
        if abs(resid)>1.e-7:
            raise ArithmeticError("热点逐镜贡献未闭合")
        data=dict(experiment=eid,scenario=sc.code,scenario_id=sc.id,source_version=sc.cfg["preset_version"],
                  grid="×".join(map(str,GRIDS[j])),metric=item,**location(grid,k),q_kw_m2=q[k],
                  L_kw_m2=limits[k],check_kw_m2=limits[k]*sc.check,shortfall_kw_m2=need,
                  share_needed=need/q[k] if q[k]>0 else None,closure_kw_m2=resid,mask_id=key(mask))
        for p in range(16):
            sel=np.flatnonzero((s.sector==p)&mask)
            if len(sel):
                main=sel[contrib[sel].argmax()]
            rows.append(dict(**data,sector=ALL[p],release_kw_m2=maps[p,k],share=maps[p,k]/q[k] if q[k]>0 else None,
                        kks=s.kks[main] if len(sel) and contrib[main]>0 else None,
                        kks_kw_m2=contrib[main] if len(sel) else None,notice=NOTE))
        nz=np.flatnonzero(mask&(contrib>0))
        idx=nz[np.argsort(-contrib[nz])]
        details.append(pd.DataFrame(dict(**data,sector=NAMES[s.sector[idx]],kks=s.kks[idx],
                    release_kw_m2=contrib[idx],rank=np.arange(len(idx))+1,
                    cumulative_kw_m2=np.cumsum(contrib[idx]))))
    return rows,details


def exclusion(s,eid,sc,mask,layers,limits):
    """Ideal zeroing of the reachable mirrors, with the old state and local limits frozen."""
    rows=[]
    def bound(label,controlled,reason=""):
        best=None
        for j,(g,m,l) in enumerate(zip(s.grids,layers,limits)):
            free=np.ones(16,bool)
            free[list(controlled)]=False
            q=m[free].sum(axis=0)
            left=sc.check*l-q
            k=int(left.argmin())
            row=dict(experiment=eid,scenario=sc.code,scenario_id=sc.id,scope=label,
                     dispatch="|".join(ALL[p] for p in controlled),control_n=len(controlled),
                     removable=int((mask&np.isin(s.sector,controlled)).sum()),
                     grid="×".join(map(str,GRIDS[j])),promoted_by=reason,**location(g,k),
                     q_background=q[k],remaining_kw_m2=left[k],max_background_kw_m2=q.max(),
                     check_limit_kw_m2=sc.check*l[k],over_cells=int(np.sum(left<0)),
                     excluded=bool(left[k]<0),notice=NOTE)
            rows.append(row)
            if best is None or row["remaining_kw_m2"]<best[0]:
                best=(left[k],j,k)
        return best
    bound("none",())
    bound("E1",E1)
    bound("E1+W1+E2",NEAR)
    selected=list(E1)
    reason=""
    for stage in range(16):
        gap,j,k=bound(f"greedy-{stage}",selected,reason)
        if gap>=0 or len(selected)==16:
            break
        at=layers[j][:,k].copy()
        at[selected]=-np.inf
        selected.append(int(at.argmax()))
        reason=ALL[s.grids[j].panel[k]]
    bound("all",FULL)
    return rows,tuple(selected)


def read_event_initial(s,prefix):
    root=EVENT/prefix
    meta=read(root/"library.json")
    sc=resolve(meta["scene"]["config"])
    with np.load(root/"control_library.npz") as raw:
        if not np.array_equal(s.kks,raw["kks"]) or meta["input_id"]!=s.signature:
            raise ValueError("事件初态和候选镜不匹配")
        pose=raw["poses"][0]
        on=raw["masks"][0]
        temp=raw["initial_temp"]
        flow=raw["initial_flow"]
    return sc,s.beams(pose),on,temp,flow


def reachable_batches(s,sc,prefix):
    folder=EVENT/prefix/(prefix+"-batches")
    if not (folder/"mirror_actions.csv.gz").exists():
        return []
    # Reconstruct the executed pre-clear state, including any cloud-period
    # optimisation and the old pose held until the first response batch.
    from .transient import actual_beams
    from types import SimpleNamespace
    sc,b,on,temp,flow=read_event_initial(s,prefix)
    moves=pd.read_csv(folder/"mirror_actions.csv.gz")
    moves=moves[moves.after_cloud]
    if moves.empty:
        return []
    moves=moves[moves.cycle==moves.cycle.min()]
    timeline=pd.read_csv(folder/"timeline.csv")
    left=timeline.index[timeline.time_s==0][-1]
    with np.load(folder/"trajectory.npz") as r, np.load(EVENT/prefix/"control_library.npz") as cat:
        state_rows={n:i for i,n in enumerate(r["number"])}
        states,masks,pose_ids=r["state_index"],r["masks"],r["pose_ids"]
        k=state_rows[states[left]]
        on=masks[k]
        initial_pose=pose_ids[k]
        lib=SimpleNamespace(s=s,cache={},poses=cat["poses"],tau=cat["dni_under"]/s.dni)
        b=actual_beams(lib,on,initial_pose,1.)
        temp=r["salt"][left,2]
        flow=timeline.loc[left,["flow_a","flow_b"]].to_numpy(float)
    # Track the original limiting grid cell as well as the worst cell after
    # every completed batch. A relieved local spot can coexist with a new one.
    if sc.modifier!="off_fixed" or timeline.recovery.iloc[left]!=1.:
        raise ValueError("本批归因要求固定限值与阶跃云散")
    originals=[]
    for j,g in enumerate(s.grids):
        limits=sc.grid(g,s.model.rec,means(temp),flow)
        initial=incident(b,g)
        ratio=np.divide(initial,limits,out=np.where(initial>0,np.inf,0.),where=limits>0)
        idx=int(ratio.argmax())
        if not np.isclose(initial.max(),timeline.loc[left,"peak_kw_"+str(j)],atol=1.e-7,rtol=0):
            raise ValueError("云散时刻旧光斑与归档不一致")
        originals.append((idx,float(initial[idx]),limits))
    rows=[]
    eligible=np.zeros(s.n,bool)
    previous=[x[1] for x in originals]
    for batch,part in moves.groupby("batch"):
        effective=part.loc[part.status=="effective","kks"].to_numpy()
        eligible |= np.isin(s.kks,effective)
        at=float(part.leave_s.max())
        match=timeline.index[(timeline.side=="after") & np.isclose(timeline.time_s,at,atol=1.e-9,rtol=0)]
        if len(match)!=1:
            raise ValueError(f"无法定位批次生效后的实际镜位 {folder.name} {batch}")
        t=int(match[0])
        pos=state_rows[states[t]]
        actual=actual_beams(lib,masks[pos],pose_ids[pos],1.)
        if not (np.array_equal(masks[pos][~eligible],on[~eligible])
                and np.array_equal(pose_ids[pos][on&~eligible],initial_pose[on&~eligible])):
            raise ValueError("可达清单之外的旧光斑发生了变化")
        for j,g in enumerate(s.grids):
            q=incident(b,g,on&~eligible)
            idx,start,limits=originals[j]
            actual_spot=float(footprints(actual,g.points[[idx]],g.normals[[idx]]).sum())
            actual_margin=float(timeline.loc[t,"left_"+str(j)])
            k=int(np.argmin(sc.check*limits-q))
            ideal_margin=float(sc.check*limits[k]-q[k])
            if actual_margin>ideal_margin+1.e-7 or actual_spot<q[idx]-1.e-7:
                raise ArithmeticError("实动后的光斑低于全撤乐观下界")
            rows.append(dict(experiment=prefix+"-batches",batch=batch,time_s=at,
                     initial_mask=key(on),initial_pose=key(initial_pose),cycle=int(part.cycle.min()),
                     reached=int(eligible.sum()),reached_old=int((eligible&on).sum()),grid=str(GRIDS[j]),
                     **location(g,k),remaining_kw_m2=ideal_margin,
                     original_cell=idx,original_panel=ALL[g.panel[idx]],original_q_kw_m2=start,
                     original_check_kw_m2=sc.check*limits[idx],original_after_kw_m2=actual_spot,
                     batch_relief_kw_m2=previous[j]-actual_spot,original_left_kw_m2=sc.check*limits[idx]-actual_spot,
                     executed_plan=timeline.loc[t,"plan"],actual_min_left_kw_m2=actual_margin,
                     all_grids_left_kw_m2=timeline.loc[t,"min_left"],scenario_id=sc.id,
                     excluded=bool(q[k]>sc.check*limits[k]),notice=NOTE))
            previous[j]=actual_spot
    return rows


def capacity_audit(s):
    df,masks=old_moments(s)
    t=df.index[(df.scenario=="sudden")&(df.seconds==300)][0]
    b,*_=old_beam(s,df,t,t-1)
    jobs=[("B00-hold",resolve("S3-P0"),b,masks[t-1],None,None),
          ("B00-static",resolve("S3-P0"),s.beams(),s.mask[0],None,None)]
    for prefix,_ in event_sets():
        jobs.append((prefix,*read_event_initial(s,prefix)))
    matrix,hot,rows,batches,all_mirrors=[],[],[],[],[]
    scopes={}
    for eid,sc,b,on,temp,flow in jobs:
        maps=[sector_maps(s,b,on,g) for g in s.grids]
        limits=[sc.grid(g,s.model.rec,means(temp) if temp is not None else None,flow) for g in s.grids]
        matrix.extend(powers(s,eid,maps[0],s.grids[0]))
        for j in range(3):
            found,detail=cells(s,eid,sc,b,on,maps[j],limits[j],j)
            hot.extend(found)
            all_mirrors.extend(detail)
        arr,selected=exclusion(s,eid,sc,on,maps,limits)
        rows.extend(arr)
        scopes[eid]=selected
        if eid.startswith("E-"):
            batches.extend(reachable_batches(s,sc,eid))
        print(eid,"扩区",NAMES[list(selected)],flush=True)
    csv_out(OUT/"power_matrix.csv",matrix)
    csv_out(OUT/"hotspot_sources.csv",hot)
    csv_out(OUT/"hotspot_kks.csv.gz",pd.concat(all_mirrors,ignore_index=True))
    csv_out(OUT/"control_capacity.csv",rows)
    csv_out(OUT/"reachable_capacity.csv",batches)
    write_json(OUT/"cases"/"greedy_scopes.json",scopes)
    return scopes


def scope_experiment(spec):
    prefix,source,domain,perm=spec
    with threadpool_limits(limits=1):
        s=snapshot()
        sc,_,on,temp,flow=read_event_initial(s,prefix)
        lib=Library(s,sc,OUT/"static"/source,panel="E1",permission=perm,cloud_panel="E2")
        temp_difference=float(np.abs(temp-lib.initial_temp).max())
        if (not np.array_equal(lib.initial_mask,on) or temp_difference>1.e-9 or
                not np.array_equal(flow,lib.initial_flow)):
            raise ArithmeticError(f"扩区前改变了镜单或热工初态 ΔT={temp_difference}")
        # Different sector summation order can affect the last bit of a
        # temperature. Copy the frozen initial state, including all 16 outlets.
        lib.initial_temp=temp.copy()
        lib.initial_id=key(on,lib.pose,temp,flow,s.vector,lib.tau)
        if lib.initial_id!=read(EVENT/prefix/"library.json")["initial"]:
            raise ValueError("冻结初态哈希校验不通过")
        base=prefix+"-aimE1-"+domain
        root=EVENT/base
        lib.diagnostic(root)
        write_json(root/"initial_match.json",dict(initial_id=lib.initial_id,reference=prefix,
            pre_copy_max_c=temp_difference,post_copy_max_c=float(np.max(np.abs(lib.initial_temp-temp))),
            kks_equal=True,flow_equal=True))
        rows=[]
        for label,tr in (("react",Trial()),("instant",Trial(ideal=True,delay=0.)),
                         ("reserve",Trial(strategy="D4",reserve=.4))):
            eid=base+"-"+label
            folder=root/eid
            if (folder/"event.json").exists():
                row=read(folder/"event.json")
                if row["library_id"]!=lib.id:
                    raise ValueError("投撤库不一致")
            else:
                res=experiment(lib,tr,eid,True)
                row=res["summary"]
                row.update(category="permission",series=base,detail=True,clock_source="wall_measured",
                           cloud_panel="E2",dispatch_scope=domain)
                save_test(res,folder,True)
            rows.append(row)
        csv_out(root/"event_summary.csv",rows)
        print(base,rows[-1]["reason"],flush=True)
        return rows


def scope_suite(scopes,workers=4):
    tasks=[]
    for prefix,source in event_sets()[:4]:
        for name,perm in (("E1",E1),("near",NEAR),("greedy",tuple(scopes[prefix])),("all",FULL)):
            tasks.append((prefix,source,name,perm))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=sum(pool.map(scope_experiment,tasks),[])
    csv_out(OUT/"permission_replay.csv",rows)
    from .events import collect_events
    collect_events()
