"""Rebuild a unique, auditable index for the study without including preliminary pilot results."""
from __future__ import annotations

from dataclasses import fields
from pathlib import Path
import json
import shutil
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
import importlib.metadata as packages

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info

from .common import OUT, ROOT, NOTE, CASE, BASE, GRIDS, MASS, key, csv_out, write_json, json_safe, sha
from .afd import ALL, BOOK, resolve, preset, PRESETS_FILE
from .jobs import read, page
from .sweep import STATIC, collect
from .events import EVENT
from .transient import Trial

ALL_TEXT="|".join(ALL)


def data(name):
    return pd.read_csv(OUT/(name+".csv"),low_memory=False)


def text_json(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,default=json_safe,allow_nan=False,separators=(",",":"))


def standard(meta):
    cfg=meta["config"]
    t=cfg["thermal"]
    return dict(scenario=meta["code"],scenario_id=meta["id"],source=meta["source"],
       basis=meta["basis"],version=meta["version"],severity=cfg["severity"],profile=cfg["profile"],
       beta=cfg["beta"],mean_kw=meta["L0"],scope="|".join(meta["panels"]),modifier=cfg["state_modifier"],
       background=cfg["background"],initial=cfg["initial_state"],a=t["a"],b=t["b"],
       unit=cfg["unit"],margin=cfg["margin"],solver_reserve=cfg["solver_reserve"],notice=NOTE)


def extrema(frame):
    row=frame.loc[frame.left.idxmin()]
    r=frame.loc[frame.check_ratio.idxmax()] if frame.check_ratio.notna().any() else row
    q=frame.loc[frame.q.idxmax()]
    return dict(peak_kw=q.q,q_panel=q.q_panel,q_z_m=q.q_z_m,q_az_deg=q.q_az_deg,
       max_check=r.check_ratio,hot_panel=r.check_ratio_panel,hot_z=r.check_ratio_z_m,hot_az=r.check_ratio_az_deg,
       check_grid=r.grid,min_left=row.left,tight_panel=row.left_panel,tight_z_m=row.left_z_m,
       tight_az_deg=row.left_az_deg,tight_grid=row.grid,work_pass=bool(frame.work_pass.all()),
       raw_pass=bool(frame.afd_pass.all()),optical_pass=bool(frame.check_pass.all()))


def refresh_page(folder):
    checks=read(folder/"checksums.json")
    for filename,expected in checks.items():
        if sha(folder/filename)!=expected:
            raise ValueError(f"{folder.name}/{filename} 文件检查失败")
    content=read(folder/"result.json")
    newer=page(content)
    file=folder/"replay.html"
    if newer!=file.read_text(encoding="utf8"):
        file.write_text(newer,encoding="utf8")
        checks["replay.html"]=sha(file)
        write_json(folder/"checksums.json",checks)


def provenance():
    """The four steady-state checks start at the clear static plan, not at a cloudy state."""
    from .common import snapshot
    from .events import collect_events
    s=snapshot()
    changed=False
    for f in EVENT.glob("*/*-steady/event.json"):
        item=read(f)
        with np.load(STATIC/item["static_source"]/"static.npz") as v:
            original=key(v["on"],v["pose"],v["outlets"],v["flows"],s.vector,np.ones(s.n))
            n=int(v["on"].sum())
        if n!=item["online"] or not item["clear_start"]:
            raise ValueError("稳态初值不一致")
        if original==item["initial_id"]:
            continue
        item.update(initial_id=original,initial_mask=n)
        write_json(f,item)
        csv_out(f.with_name("event_summary.csv"),[item])
        extended=OUT/"recovery"/f.parent.parent.name/("R-"+item["experiment"])/"summary.json"
        if extended.exists():
            ext=read(extended)
            ext.update(initial_id=original,initial_mask=n)
            write_json(extended,ext)
            part=pd.DataFrame([read(x) for x in sorted(extended.parent.parent.glob("*/summary.json"))])
            csv_out(extended.parent.parent/"summary.csv",part)
        changed=True
    if changed:
        collect_events()
        if (OUT/"recovery_summary.csv").exists():
            csv_out(OUT/"recovery_summary.csv",pd.concat(
                [pd.read_csv(f) for f in sorted((OUT/"recovery").glob("*/summary.csv"))],
                ignore_index=True))


def build_index():
    provenance()
    collect(standalone=False)
    comparisons=[]
    scenes=[]
    static_meta={}
    static_details={}
    def add(meta,payload,row,folder):
        common=standard(meta)
        for k in ["experiment","mode","method","comparison_type","input_id","mask_id","plan_id",
                  "initial_id","initial_mask_id","static_source","background_id","sector_background",
                  "aim_permission","mask_permission","start_s","end_s","reference","time","dni",
                  "parent","category","library_id"]:
            common[k]=row.get(k)
        common.update(path=folder.relative_to(OUT).as_posix(),receiver=ALL_TEXT)
        if row.get("scenario_id",meta["id"])!=meta["id"]:
            raise ValueError("场景ID不符 "+row["experiment"])
        scenes.append(dict(**common,effective_config=text_json(payload)))
        comparisons.append({**row,**common})
    stamp=read(BASE/"case.json")
    for p in sorted(STATIC.glob("*/config.json")):
        folder=p.parent
        cfg=read(p)
        sc=cfg["afd"]
        static_meta[folder.name]=cfg
        if (folder/"failure.json").is_file():
            result=read(folder/"failure.json")
            for field in ("detail","request"):
                result.pop(field,None)
            result.update(method="not_solved",comparison_type="failed_input_or_solver")
        else:
            refresh_page(folder)
            result=read(folder/"summary.json")
            result.update(extrema(pd.read_csv(folder/"grids.csv")))
            fixed=cfg["initial"]=="fixed_old"
            result.update(comparison_type="fixed_plan" if fixed else "reoptimized",
                          aim_permission="none" if fixed else ALL_TEXT,mask_permission="none" if fixed else ALL_TEXT)
            with np.load(folder/"static.npz") as arr:
                static_details[folder.name]=dict(temp=arr["outlets"].tolist(),flows=arr["flows"].tolist(),
                       pose=arr["pose"].tolist(),initial_mask_id=key(arr["on"]))
        add(sc,cfg,result,folder)
    with np.load(BASE/"static.npz") as p:
        b00=np.unpackbits(p["masks"],axis=1,count=stamp["mirrors"]).astype(bool)
    for folder in sorted((OUT/"E1").iterdir()):
        if not (folder/"input.json").exists():
            continue
        cfg=read(folder/"input.json")
        sc=cfg["scenario_detail"]
        passed=(folder/"grids.csv").exists()
        grids=pd.read_csv(folder/("grids.csv" if passed else "background.csv"))
        for result in read(folder/"result.json"):
            method=result["method"]
            result.update(parent=folder.name,experiment=folder.name+"-"+method,mode="static_E1",
                          comparison_type="fixed_background_reoptimized",sector_background=cfg["background"],
                          aim_permission="E1",mask_permission="E1")
            selected=grids
            if passed and result["feasible"]:
                with np.load(folder/(method+".npz")) as z:
                    selected=grids[(grids.method==method)&(grids.plan==key(z["choice"]))]
                    if len(selected)!=3:
                        raise ValueError("缺少 E1 整镜复核")
                    result.update(added=int((z["mask"]&~b00[0]).sum()),removed=int((~z["mask"]&b00[0]).sum()))
            if len(selected):
                result.update(extrema(selected))
            if not passed:
                result.update(diagnostic_scope="background_only")
            add(sc,{**cfg,"method":method,"experiment":result["experiment"],"flow_kg_s":[426.8,426.8]},
                result,folder)
    trial_fields=[f.name for f in fields(Trial)]
    libraries={p.parent.name:read(p) for p in EVENT.glob("*/library.json")}
    verified={}
    if (OUT/"validation/clock_verification.csv").is_file():
        clock=data("validation/clock_verification")
        if clock.experiment.duplicated().any() or not clock.matches.all():
            raise ValueError("动态重放与执行档案存在冲突")
        verified=clock.set_index("experiment").to_dict("index")
    roots=[("dynamic",EVENT,"event.json"),("dynamic_extended",OUT/"recovery","summary.json")]
    for mode,base,name in roots:
        for path in sorted(base.glob("*/*/"+name)):
            f=path.parent
            src=read(path)
            meta=libraries[f.parent.name]
            cfg=static_meta[src["static_source"]]
            sc=meta["scene"]
            if meta["library"]!=src["library_id"] or sc["id"]!=cfg["scenario_id"]:
                raise ValueError("动态输入版本不一致 "+f.name)
            aim="none" if src["strategy"] in ("D0","D1") else src["panel"]
            scope="none" if src["strategy"] in ("D0","D2") else src["permission"]
            details=static_details[src["static_source"]]
            local=dict(scenario=sc,experiment=f.name,trial={k:src[k] for k in trial_fields},
              source=src["static_source"],input_id=src["input_id"],library=src["library_id"],
              library_path="events/"+f.parent.name+"/control_library.npz",
              start_s=src["start_s"],end_s=src["end_s"],time=cfg["time"],dni=cfg["dni"],
              start_kind="clear_static" if src["clear_start"] else "cloud_steady",
              initial_id=src["initial_id"],initial_mask_id=src["mask_id"],
              initial_temp=details["temp"] if src["clear_start"] else meta["initial_temperature"],
              initial_flow=details["flows"] if src["clear_start"] else meta["initial_flow"],
              cloud="clear" if src["clear_start"] else meta["cloud"],aim_permission=aim,mask_permission=scope,
              target=src["panel"],receiver=ALL,clock_source=src["clock_source"],masses=MASS)
            row={k:v for k,v in src.items() if k not in ("notice","permission")}
            row.update(mode=mode,method=src["strategy"],comparison_type=("ideal_lookahead" if src["lead"] else
                      "instantaneous" if src["ideal"] else "independent_replay"),feasible=src["passed"],
                      time=cfg["time"],dni=cfg["dni"],aim_permission=aim,mask_permission=scope,
                      initial_mask_id=src["mask_id"],hot_panel=src.get("ratio_panel"),
                      hot_z=src.get("ratio_z_m"),hot_az=src.get("ratio_az_deg"),check_grid=src.get("ratio_grid"))
            trace=f/("timeline.csv" if mode=="dynamic" else "timeline.csv.gz")
            if not trace.is_file():
                raise ValueError("缺少动态时间轴 "+f.name)
            # Link the final identifier to its execution state without representing a pose as a mask.
            if src.get("detail") and (f/"trajectory.npz").exists():
                with np.load(f/"trajectory.npz") as v:
                    k=int(np.flatnonzero(v["number"]==v["state_index"][-1])[0])
                    row["mask_id"]=key(v["masks"][k])
            else:
                row["mask_id"]=None
            if f.name in verified:
                repeat=verified[f.name]
                if (repeat["initial_id"]!=src["initial_id"] or repeat["plan_id"]!=src["plan_id"]
                        or abs(repeat["energy_mwh"]-src["energy_mwh"])>1.e-8
                        or (row["mask_id"] and row["mask_id"]!=repeat["mask_id"])):
                    raise ValueError("请重新核对动态试验 "+f.name)
                row.update({k:repeat[k] for k in ["mask_id","first_clear_sample_s","episodes",
                    "known_over_while_invalid","worst_known_left_while_invalid",
                    "first_known_violation_while_invalid_s"]})
                row.update(clock_verified=True, clock_solve_s=repeat["solve_s"],clock_verify_s=repeat["verify_s"])
            row.update(tight_panel=src.get("tight_panel"),tight_grid=src.get("tight_grid"))
            add(sc,local,row,f)
    for directory in ("replays","replays_extended"):
        for folder in (OUT/directory).iterdir() if (OUT/directory).is_dir() else ():
            if directory=="replays_extended" and not folder.name.startswith("R-"):
                continue
            if (folder/"checksums.json").is_file():
                refresh_page(folder)
    table=pd.DataFrame(comparisons)
    config=pd.DataFrame(scenes)
    if table.experiment.duplicated().any() or not table.experiment.equals(config.experiment):
        raise ValueError("试验索引非一一对应")
    front="experiment scenario scenario_id mode comparison_type method feasible reason power_mw energy_mwh online off added removed hot_panel hot_z hot_az max_check tight_panel tight_z_m tight_az_deg min_left peak_a_c peak_b_c elapsed_s plan_id initial_mask_id mask_id path".split()
    csv_out(OUT/"afd_comparison.csv",table[front+[k for k in table if k not in front]])
    csv_out(OUT/"afd_scenarios.csv",config)
    for src in PRESETS_FILE.parent.iterdir():
        if src.is_file():
            dest=OUT/"cases"/"hami_v3"/src.name
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(src,dest)
    shutil.copy2(PRESETS_FILE,OUT/PRESETS_FILE.name)
    return table


def manifest():
    path=OUT/"cases"/"B00"/"environment.json"
    b=read(path) if path.exists() else {}
    sources=[*sorted((ROOT/"src"/"cspaps"/"hami_v3").glob("*.py")),
             *sorted((ROOT/"src"/"cspaps"/"data"/"hami").glob("*.*")),
             *(ROOT/"src"/"cspaps"/name for name in ["cli.py","hami.py","hami_dashboard.py","hami_study.py",
               "receiver.py","hami_files.py","optics.py","sun.py","clouds.py"]),
             *sorted((ROOT/"cases"/"hami_v3").glob("*.*")),ROOT/"scripts"/"run_hami_v3.sh",ROOT/"scripts"/"check_hami_v3_ui.cjs",
             ROOT/"scripts"/"check_hami_v3_project.py", ROOT/"docs"/"HAMI-SOURCES.md",
             ROOT/"docs"/"HAMI-V3.md",ROOT/"tests"/"test_hami_v3.py", ROOT/"pyproject.toml", ROOT/"README.md"]
    git_env={k:v for k,v in os.environ.items() if k!="GIT_CONFIG_COUNT"}
    def git(*args):
        r=subprocess.run(["git",*args],cwd=ROOT,capture_output=True,text=True,env=git_env)
        return r.stdout.strip() if not r.returncode else None
    env=dict(sha=git("rev-parse","HEAD"),branch=git("branch","--show-current"),
             status=git("status","--short"),python=sys.version,platform=platform.platform(),
             cpu_count=os.cpu_count(),threadpools=threadpool_info(),
             dependencies={name:packages.version(name) for name in
               ["scipy","numpy","numba","pvlib","matplotlib","pandas","threadpoolctl","PyYAML"]},
             threads={s:os.environ.get(s) for s in ["CSPAPS_GPU","NUMBA_NUM_THREADS","MKL_NUM_THREADS",
                                                     "OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"]})
    summary=data("afd_comparison")
    version=read(BASE/"case.json")
    run=dict(name="哈密一期 APS V3",notice=NOTE,created_utc=datetime.now(timezone.utc).isoformat(),
             original=b,environment=env,input=version,seed=20261218,
             static_priority="id*2654435761 mod 2^32",config=BOOK,
             units={"time":"Asia/Shanghai or seconds from recovery","flux":"incident kW/m²",
                    "power":"absorbed MW","energy":"MWh","temperature":"°C","branch_flow":"kg/s",
                    "inventory":"kg/panel","DNI":"W/m²","azimuth":"deg north clockwise","height":"m local"},
             solver=dict(group="scipy.optimize.linprog highs defaults",E1="HiGHS LP and integer repair",
                    tolerance=1.e-9,seconds_per_subproblem=18,rounds=35,legacy_rounds=18,
                    schedule_s=15,verification="strict unrounded q <= check · 3 grids",grids=GRIDS),
             inventory=MASS,assumptions=data("assumptions").to_dict("records"),rows=len(summary),
             scope=summary.groupby("mode").size().to_dict(),index="afd_scenarios.csv",
             comparison="afd_comparison.csv",event_window=[-60,240],extended_window=[-60,720],
             source_sha256={str(f.relative_to(ROOT)):sha(f) for f in sources if f.is_file()},
             input_sha256={str(f.relative_to(OUT)):sha(f) for f in [*CASE.parent.glob("*.*"),
                              BASE/"static.npz",BASE/"replay.npz",BASE/"case.json"] if f.is_file()})
    published=[f for f in OUT.iterdir() if f.is_file() and f.name not in ("manifest.json","Hami-APS-V3.zip")]
    published.extend(f for folder in ("validation","figures") for f in (OUT/folder).glob("*") if f.is_file())
    published.extend((OUT/"replays").glob("*/replay.html"))
    published.extend((OUT/"replays_extended").glob("R-*/replay.html"))
    published.extend((OUT/"static").glob("*/checksums.json"))
    published.extend((OUT/"static").glob("*/replay.html"))
    for pattern in ("static/*/static.npz", "static/*/summary.json", "static/*/config.json",
                    "cases/hami_v3/*", "cases/*.json", "E1/E1-B00/*"):
        published.extend(f for f in OUT.glob(pattern) if f.is_file())
    run.update(result_sha256={str(f.relative_to(OUT)):sha(f) for f in sorted(published)})
    write_json(OUT/"manifest.json",run)


if __name__=="__main__":
    print(build_index().groupby("mode").size())
    manifest()
