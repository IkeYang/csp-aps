"""Acceptance checks against saved inputs and actual per-KKS histories; no simulated UI events."""
from __future__ import annotations
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor
import time

import numpy as np
import pandas as pd
from scipy.optimize import milp,LinearConstraint,Bounds
from threadpoolctl import threadpool_limits
from .common import (OUT,ROOT,NOTE,GRIDS,MASS,BASE,CASE,snapshot,sha,csv_out,write_json,key,means,
                     heat,incident)
from .afd import resolve,preset,metrics,line_example,ALL
from .events import EVENT,save_test,replay_frames
from .event_library import Library
from .transient import Trial
from .event_audit import experiment
from .jobs import read,run_path,export,pack_result,page
from .assignment import solve
from .static import NoPlan
from .sweep import STATIC

VALID=OUT/"validation"
REPLAYS=OUT/"replays"


def cli_ui():
    """Compare saved UI and CLI output, including all incident and limit samples."""
    p=VALID/"ui_cli.csv"
    checked=VALID/"browser_checks.json"
    if checked.exists() and (VALID/"browser_cases.json").exists():
        log=read(VALID/"browser_cases.json")
        if not read(checked)["passed"] or [x["id"] for x in log]!=read(checked)["ids"]:
            raise ValueError("浏览器验收尚未完成，请先执行页面联调")
        pairs=[]
        for case in log:
            if case["mode"]!="static":
                continue
            matches=[]
            for file in (VALID/"cli").glob("*/*/summary.json"):
                saved=read(file)
                if (saved["scenario_id"]==case["scenario_id"] and saved["mode"]=="static"
                        and saved["input_id"]==read(run_path(case["id"])/"summary.json")["input_id"]):
                    matches.append(saved["experiment"])
            if not matches:
                raise ValueError("缺少 CLI 对照，请使用 --out results/hami_v3/validation/cli 运行三档")
            pairs.append(dict(scenario=case["scenario"],scenario_id=case["scenario_id"],
                              ui=case["id"],cli=sorted(matches)[-1],plan=case["plan"],
                              power=case["power"],count=case["count"]))
        if len(pairs)!=3:
            raise ValueError("需要三个静态界面场景")
        csv_out(p,pairs)
    if not p.exists():
        return []
    info=pd.read_csv(p)
    details=[]
    for _,row in info.iterrows():
        ui=run_path(row.ui)
        cli=run_path(row.cli,VALID/"cli")
        cfg=read(ui/"config.json")
        if cfg["afd"]["id"]!=row.scenario_id or read(cli/"config.json")["afd"]["id"]!=row.scenario_id:
            raise AssertionError("UI and CLI configurations differ")
        sc=resolve(cfg["afd"]["config"])
        s=snapshot()
        with np.load(ui/"static.npz") as a,np.load(cli/"static.npz") as b:
            for name in a.files:
                if not np.array_equal(a[name],b[name]):
                    raise AssertionError(row.scenario+"."+name)
            for j,g in enumerate(s.grids):
                y=sc.grid(g,s.model.rec,means(a["outlets"]),a["flows"])
                assert np.array_equal(a[f"l{j}"],y)
                q=incident(s.beams(a["pose"]),g,a["on"])
                np.testing.assert_allclose(q,a[f"q{j}"],rtol=1.e-12,atol=1.e-9)
                details.append(dict(experiment="T-UI-"+row.scenario,ui=row.ui,cli=row.cli,
                    scenario=sc.code,scenario_id=sc.id,grid=str(GRIDS[j]),cells=len(y),mask_id=key(a["on"]),
                    power_mw=heat(q,g).sum(),max_error_L=np.max(np.abs(a[f"l{j}"]-y)),
                    max_error_q=np.max(np.abs(q-a[f"q{j}"])),max_error_cli=np.max(abs(q-b[f"q{j}"])),
                    work_line=key(y*sc.work),check_line=key(y*sc.check),pass_check=np.all(q<=y*sc.check)))
    csv_out(VALID/"ui_cli_cells.csv",details)
    return details


def batch_evidence():
    records=[]
    for f in sorted((VALID/"cross").glob("*/*/")):
        if (f/"failure.json").exists():
            row=read(f/"failure.json")
            records.append(dict(experiment=row["experiment"],state="invalid_input",reason=row["reason"]))
        elif (f/"event.json").exists():
            row=read(f/"event.json")
            with np.load(f/"control_library.npz") as z:
                records.append(dict(experiment=row["experiment"],scenario=row["scenario"],state=row["initial"],
                    initial_id=row["initial_id"],mask=key(z["masks"][0]),pose=key(z["poses"][0]),
                    heat=key(z["initial_temp"],z["initial_flow"]),initial_over=row["initial_over"],
                    reason=row["reason"],initial_flow_a=z["initial_flow"][0]))
    if records:
        csv_out(VALID/"batch_isolation.csv",records)


def stage_checks():
    source=ROOT/"results"/"hami_aps"
    checks=[]
    for file in sorted(BASE.glob("*.csv")):
        other=source/file.name
        if other.exists():
            checks.append(dict(name=file.name,source=sha(other),output=sha(file),equal=sha(other)==sha(file)))
    for file in sorted(BASE.glob("*.npz")):
        other=source/file.name
        if other.exists():
            with np.load(file) as a,np.load(other) as b:
                for k in a.files:
                    checks.append(dict(name=file.name+"/"+k,source=key(b[k]),output=key(a[k]),
                                  equal=bool(np.array_equal(a[k],b[k]))))
    if checks:
        csv_out(VALID/"baseline_identity.csv",checks)
    # Record each class separately. A mandatory-on single-beam toy MILP is
    # infeasible by proof. It is not the E1 study, which allows all mirrors off.
    res=milp([-1.],integrality=[1],bounds=Bounds([1],[1]),
             constraints=LinearConstraint(np.array([[2.]]),ub=[1.]))
    assert res.status==2
    out=[dict(test="T-infeasible",model="toy, x=1, 2x<=1",status="proven_infeasible",detail=res.message)]
    a=solve(np.ones((5,1,1)),np.ones((5,1)),np.array([2.]),seconds=0)
    out.append(dict(test="T-time",model="zero budget",status=a.status))
    for name,cap in [("background_over_check",[-1.]),("missing_data",[np.nan])]:
        try:
            solve(np.ones((5,1,1)),np.ones((5,1)),np.array(cap))
        except ValueError as exc:
            out.append(dict(test="T-"+name,model="input precheck",status=name,detail=str(exc)))
        else:
            raise AssertionError(name)
    from .e1 import choose_groups
    # Empty thermal removal pool under deliberately impossible residual.
    # For an exact, reproducible budget exhaustion test, create >18 independent
    # optical exceedances with a fractional average and the original rounding order.
    n=40
    maps=np.zeros((n+5,22))
    maps[:20,:20]=np.eye(20)
    grouping=np.r_[np.zeros(n,int),np.arange(1,6)]
    ranks=np.r_[np.arange(n),np.zeros(5,int)]
    try:
        choose_groups(maps,np.ones(n+5),np.r_[np.full(20,.5),1.,1.],grouping,ranks,np.zeros(20,int))
    except RuntimeError as exc:
        if str(exc)!="repair_limit":
            raise
        out.append(dict(test="T-repair",model="20 independent peaks in one panel, 18 rounds",
                        status="repair_limit",detail="no infeasibility certificate"))
    else:
        raise AssertionError("Expected repair budget exhaustion")
    csv_out(VALID/"solver_states.csv",out)


def reconstruct(eid,write=True):
    """Replay measured decision times to remove CPU load from an exact audit."""
    from dataclasses import fields
    with threadpool_limits(limits=1):
        s=snapshot()
        candidates=list(EVENT.glob("*/"+eid+"/event.json"))
        if len(candidates)!=1:
            raise ValueError("找不到唯一试验 "+eid)
        folder=candidates[0].parent
        source=read(folder/"event.json")
        meta=read(folder.parent/"library.json")
        static=STATIC/source["static_source"]
        sc=resolve(meta["scene"]["config"])
        permission=meta["mask_scope"]
        if isinstance(permission,list):
            permission=tuple(permission)
        lib=Library(s,sc,static,panel=source["panel"],permission=permission,cloud_panel=source["cloud_panel"])
        if lib.id!=source["library_id"] or s.signature!=source["input_id"]:
            raise ValueError("输入与原事件记录不符")
        if not source["clear_start"] and lib.initial_id!=source["initial_id"]:
            with np.load(folder.parent/"control_library.npz") as cat:
                assert np.array_equal(lib.initial_mask,cat["masks"][0])
                np.testing.assert_allclose(lib.initial_temp,cat["initial_temp"],atol=1.e-9,rtol=0)
                lib.initial_temp=cat["initial_temp"]
                lib.initial_id=source["initial_id"]
        tr=Trial(**{f.name:source[f.name] for f in fields(Trial)})
        log=pd.read_csv(folder/"decisions.csv",converters={k:float for k in ("solve_s","verify_s")})
        if source["clock_source"]=="timing_replay":
            ref=folder.with_name(eid.rsplit("-",1)[0]+"-0p5")
            log=pd.read_csv(ref/"decisions.csv")
        timing={row.cycle:(row.solve_s,row.verify_s) for row in log.itertuples()}
        result=experiment(lib,tr,eid,True,timing)
        diffs={}
        for field in ("energy_mwh","over_s","peak_kw","peak_a_c","peak_b_c","raw_over_s","actions"):
            diffs[field]=abs(source[field]-result["summary"][field])
            if diffs[field]>1.e-8:
                raise ArithmeticError("重放超差 "+field+" "+str(diffs[field]))
        if result["summary"]["passed"]!=source["passed"] or result["summary"]["plan_id"]!=source["plan_id"]:
            raise ValueError("复算与原镜单或判定不一致")
        record=dict(experiment=eid,passed=source["passed"],plan_id=source["plan_id"],**diffs)
        if write:
            dest=REPLAYS/eid
            dest.mkdir(exist_ok=True,parents=True)
            for path in ["static.npz","mirrors.csv","curve.csv","grids.csv","iterations.csv"]:
                shutil.copy2(static/path,dest/path)
            cfg=read(static/"config.json")
            cfg.update(experiment=eid,mode="dynamic",panel=source["panel"],event=source,
                       source_experiment=static.name,initial_id=source["initial_id"],library=lib.id)
            write_json(dest/"config.json",cfg)
            summary=read(static/"summary.json")
            summary.update(experiment=eid,mode="dynamic",panel=source["panel"],static_pass=summary["feasible"],
                    event_mwh=source["energy_mwh"],feasible=source["passed"],reason=source["reason"],
                    event_status=source)
            write_json(dest/"summary.json",summary)
            for filename in ("mirrors.csv","curve.csv"):
                df=pd.read_csv(dest/filename)
                df["experiment"]=eid
                csv_out(dest/filename,df)
            save_test(result,dest,True)
            # Preserve original wall times separately from replay verification times.
            shutil.copy2(folder/"decisions.csv",dest/"decisions.csv")
            shutil.copy2(folder/"event.json",dest/"event.json")
            shutil.copy2(folder/"event_summary.csv",dest/"event_summary.csv")
            write_json(dest/"replay.json",dict(scenario_id=sc.id,input_id=s.signature,summary=source,
                 frames=replay_frames(result),batches=result["run"].movements,
                 decisions=log.replace({np.nan:None}).to_dict("records"),event_grids=result["grids"],
                 masses=result["masses"],notice=source["notice"]+"。端点延迟切换，扫掠路径待核。"))
            write_json(dest/"reproduction.json",record)
            export(s,dest,sc)
        return record


def all_checks():
    VALID.mkdir(exist_ok=True,parents=True)
    stage_checks()
    cli_ui()
    batch_evidence()
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(reconstruct,["E-S3-P0-D3","E-S3-P0-D4","E-S1-P3-D3","EF-combined-D4",
                                       "E-S5-P3-mask-pm0p001-d9p6875","E-S5-P3-mask-pm0p001-d10"]))
    csv_out(VALID/"replay_difference.csv",rows)


if __name__=="__main__":
    all_checks()
