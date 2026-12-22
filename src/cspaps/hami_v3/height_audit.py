"""Cross-check every equal-height G/H1 pair against both denser meshes and two salt branches."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from threadpoolctl import threadpool_limits
import numpy as np
import pandas as pd

from cspaps.hami import SALT_OUTLET_DESIGN_C, RATED_FLOW, salt_temperatures
from .afd import resolve, audit
from .common import OUT, GRIDS, NOTE, heat, key, incident, snapshot, csv_out
from .e1 import E1, tasks, responses, choose_groups, reduce_problem
from .jobs import read

DEST=OUT/"audits"/"height"


def run_one(task):
    with threadpool_limits(limits=1):
        folder=E1/task.eid
        if not (folder/"trials.csv").exists():
            return []
        meta=read(folder/"input.json")
        sc=resolve(meta["scenario_detail"]["config"])
        s=snapshot(task.time,task.dni)
        target=DEST/task.eid
        target.mkdir(exist_ok=True,parents=True)
        checkfile=target/"verification.csv"
        expected=pd.read_csv(folder/"trials.csv")
        if checkfile.exists():
            cache=pd.read_csv(checkfile)
            if (len(cache)==42 and (cache.scenario_id==sc.id).all() and
                (cache.input_id==s.signature).all() and (cache.background_id==meta["background_id"]).all()
                and set(cache.plan_id)==set(expected[expected.method.isin(["G","H1"])].plan_id)):
                return cache.to_dict("records")
        with np.load(folder/"background.npz") as info:
            idx=np.flatnonzero(info["control"]&s.available)
            pose,on=info["pose"],info["mask"]
        if key(on,pose)!=meta["background_id"] or s.signature!=meta["input_id"]:
            raise ValueError(task.eid+" E1 背景或输入校验失败")
        q0=[incident(s.beams(pose),grid,on) for grid in s.grids]
        limits=[sc.grid(grid,s.model.rec) for grid in s.grids]
        z,beams,F,p,cap,_,panel,bg=responses(s,idx,target,
                                  (limits[0]*sc.work,limits[0]*sc.check),q0[0])
        group=s.model.group[idx]%6
        ranks=s.model.ranks[idx]
        if task.grid_north:
            priority=(s.model.field.ids[idx].astype(np.uint64)*2654435761)%(2**32)
            group=np.zeros(len(idx),int)
            ranks=group.copy()
            for j,sub in enumerate(np.array_split(np.argsort(np.linalg.norm(s.model.field.xyz[idx,:2],axis=1)),6)):
                group[sub]=j
                ranks[sub[np.argsort(priority[sub])]]=np.arange(len(sub))
        rows=[]
        plans={}
        for k in range(7):
            g,_=choose_groups(F[:,k],p[:,k],cap,group,ranks,panel)
            g.choice[g.choice>=0]=k
            h=reduce_problem(F,p,cap,[k],g.choice)
            for name,item in [("G",g),("H1",h)]:
                ref=expected[(expected.method==name)&(expected.allowed.astype(str)==str(k))].iloc[0]
                if key(item.choice)!=ref.plan_id or abs(bg+item.power-ref.power_mw)>1.e-7:
                    raise ValueError(f"{task.eid} k={k} {name} 复核镜单或功率与原试验不符")
                mask=item.choice>=0
                plans[f"{name}_{k}"]=mask
                for j,grid in enumerate(s.grids):
                    q=q0[j]+incident(beams[k],grid,mask)
                    power=heat(q,grid)
                    temp=salt_temperatures(power,RATED_FLOW)[:,-1]
                    measured=audit(q,limits[j],sc,grid)
                    rows.append(dict(experiment=task.eid,scenario=sc.code,scenario_id=sc.id,
                        input_id=s.signature,background_id=meta["background_id"],method=name,
                        k=k,z_m=z[k],azimuth_deg=pose[0,0],grid="×".join(map(str,GRIDS[j])),
                        plan_id=ref.plan_id,power_mw=power.sum(),peak_a_c=temp[0],peak_b_c=temp[1],
                        e1_on=mask.sum(),feasible=bool(measured["check_pass"] and (temp<=SALT_OUTLET_DESIGN_C).all()),
                        **measured,notice=NOTE))
        np.savez_compressed(target/"choices.npz",idx=idx,kks=s.kks[idx],**plans)
        csv_out(checkfile,rows)
        print(task.eid,"verified",len(rows),flush=True)
        return rows


def all_heights(workers=5):
    with ProcessPoolExecutor(max_workers=max(1,min(6,workers))) as pool:
        df=pd.DataFrame([r for part in pool.map(run_one,tasks()) for r in part])
    csv_out(OUT/"height_grids.csv",df)
    passed=df.groupby(["experiment","k","method"]).feasible.all()
    sel=[]
    for (eid,k),g in df[df.grid=="192×48"].groupby(["experiment","k"]):
        row=g.set_index("method")
        ok=passed.loc[eid,k].all()
        a,b=(row.loc[m,"power_mw"] for m in ("G","H1"))
        sel.append(dict(experiment=eid,k=k,z_m=row.iloc[0].z_m,G=a,H1=b,
                 delta_mw=b-a if ok else None,delta_percent=(b/a-1)*100 if ok and a else None,
                 G_pass=passed.loc[eid,k,"G"],H1_pass=passed.loc[eid,k,"H1"],
                 fewer_off=row.loc["H1","e1_on"]-row.loc["G","e1_on"] if ok else None,notice=NOTE))
    csv_out(OUT/"same_height.csv",sel)


if __name__=="__main__":
    all_heights()
