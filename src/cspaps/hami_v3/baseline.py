"""Recreate the legacy B00 reference and reconcile the control population and energy."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

from cspaps import sun
from cspaps.hami import (optimize_load, panel_heat, RATED_FLOW, PATH_INDEX, SERIES_PATHS,
                         SALT_CP_J_KG_K, salt_temperatures)
from cspaps.hami_study import CASE_PATH
from .common import (ROOT, OUT, BASE, CASE, NAMES, NOTE, key, sha, snapshot, csv_out, write_json,
                     subset, incident, heat, location)

GRID_NORTH = np.degrees(np.arctan(np.tan(np.radians(94.9670648611 - 96)) *
                                  np.sin(np.radians(43.6183686667))))


def bootstrap():
    dest = CASE.parent
    if not CASE.exists():
        dest.mkdir(parents=True, exist_ok=True)
        if not CASE_PATH.with_name("layout.csv").exists():
            subprocess.run([sys.executable, str(ROOT/"scripts"/"adapt_hami.py")], check=True)
        for name in ("case.yaml", "layout.csv", "kks_map.csv"):
            shutil.copy2(CASE_PATH.with_name(name), dest/name)
    from .provenance import freeze
    freeze()
    if not (BASE/"replay.npz").exists():
        subprocess.run([sys.executable, "-m", "cspaps.hami_study", "--case", str(CASE),
                        "--output", str(BASE), "--panel", "E2"], check=True, cwd=ROOT)
    for name in ("response","flux","thermal"):
        if not (BASE/(name+"_audit.csv")).exists():
            cmd=[sys.executable, "scripts/check_hami_"+name+".py", "--input", str(BASE)]
            if name!="thermal":
                cmd.extend(["--case",str(CASE)])
            subprocess.run(cmd, check=True, cwd=ROOT)


def per_mirror(beams, grid, batch=128):
    p = []
    for i in range(0, len(beams.power), batch):
        b = subset(beams, slice(i, i+batch))
        n = len(b.power)
        f = b.grouped(grid, np.arange(n), n)
        p.append(f.sum(axis=1)*grid.cell_area/1000.)
    return np.concatenate(p)


def independent_intercept(b, rec, steps=1024):
    """Independent integration: Gaussian CDF over vertical span and midpoint azimuth quadrature."""
    az = (np.arange(steps)+.5)*(2*np.pi/steps)
    xx, yy = np.sin(az), np.cos(az)
    result = []
    for i in range(0, len(b.power), 256):
        sub = subset(b, slice(i, i+256))
        tx, ty, tz = (x[:, None] for x in sub.t.T)
        rho = np.hypot(tx, ty)
        hx, hy = tx/rho, ty/rho
        dx = rec.radius*xx + rec.center[0] - sub.aim[:, 0, None]
        dy = rec.radius*yy + rec.center[1] - sub.aim[:, 1, None]
        sigma = sub.sigma[:, None]
        u = (hy*dx-hx*dy)/sigma
        v = tz*(hx*dx+hy*dy)
        z = sub.aim[:, 2, None]
        cdf = ndtr(((rec.top-z)*rho-v)/sigma)-ndtr(((rec.bottom-z)*rho-v)/sigma)
        value = (np.maximum(0, -tx*xx-ty*yy) * np.exp(-.5*u*u) * cdf /
                 (rho*sigma*np.sqrt(2*np.pi)))
        result.append(value.mean(axis=1)*2*np.pi*rec.radius*sub.power/1000)
    return np.concatenate(result)


def geometry(s):
    xy = s.model.field.xyz
    angle = np.degrees(np.arctan2(xy[:, 0], xy[:, 1])) % 360
    bearing = (angle-GRID_NORTH) % 360
    sector = (bearing//22.5).astype(int)
    rows = pd.DataFrame(dict(id=s.model.field.ids, kks=s.kks, available=s.available,
                             true_deg=angle, grid_deg=bearing, original=NAMES[s.sector],
                             grid_north=NAMES[sector], changed=s.sector != sector))
    csv_out(OUT/"sector_crosswalk.csv", rows)
    summary = dict(true_e1=int((s.sector == 0).sum()), grid_e1=int((sector == 0).sum()),
                   entered=int(((s.sector == 0) & (sector != 0)).sum()),
                   left=int(((s.sector != 0) & (sector == 0)).sum()),
                   different=int((s.sector != sector).sum()), grid_north_deg=GRID_NORTH)
    return summary


def reproduce():
    bootstrap()
    s = snapshot()
    geometry_result = geometry(s)
    ref = pd.read_csv(BASE/"static_comparison.csv")
    grid = s.grids[0]
    stages, records, powers = [], [], {}
    def save(case, reference, value, unit, q, g, mask, sec=0, peak_time=None, reason="显示舍入"):
        records.append(dict(experiment="B00", item=case, reference=reference, computed=value,
                            delta=value-reference, unit=unit, inputs="complete", sec=sec,
                            outlet_time_s=peak_time, grid="×".join(map(str, g.shape[::-1])),
                            **location(g, int(q.argmax())), mask_id=key(mask), reason=reason, notice=NOTE))
    for idx, (kind, pose) in enumerate([("aps", s.pose), ("center", s.model.middle)]):
        t = time.perf_counter()
        b, maps = s.model.response(pose, s.vector, s.dni)
        plan = optimize_load(maps, grid)
        counts = np.floor(plan.fraction * s.model.sizes + 1.e-7).astype(int)
        rounded = s.model.ranks < counts[s.model.group]
        q, mask = s.model.operate(b, maps, plan=plan)
        assert np.array_equal(mask, s.mask[idx])
        fine = incident(b, s.grids[1], mask)
        for label, frac, flux, g in [
            ("all", np.ones(s.n), maps.sum(axis=0)/1000, grid),
            ("continuous", plan.fraction[s.model.group], (plan.fraction@maps)/1000, grid),
            ("round", rounded, incident(b, grid, rounded), grid),
            ("repair", mask, q/1000, grid),
            ("check", mask, fine, s.grids[1])]:
            p = heat(flux, g)
            temp = salt_temperatures(p, RATED_FLOW)
            stages.append(dict(experiment="B00", method=kind, stage=label, count=frac.sum(),
                               intercepted_mw=flux.sum()*g.cell_area/1000, absorbed_mw=p.sum(),
                               outlet_a=temp[0,-1], outlet_b=temp[1,-1], peak_kw=flux.max(),
                               grid="×".join(map(str, g.shape[::-1])), mask_id=key(frac),
                               work_pass=flux.max()<=938, check_pass=flux.max()<=950,
                               elapsed_s=time.perf_counter()-t, notice=NOTE))
        save(kind, [323.092,266.098][idx], panel_heat(q, grid).sum(), "MW",q,grid,mask)
        raw = maps.sum(axis=0)
        save(kind+"_raw",[122.67,182.58][idx],raw.max()/1.e4,"%",raw,grid,np.ones(s.n,bool))
        if idx == 0:
            save("aps_check",93.90,fine.max()/10,"%",fine,s.grids[1],mask)
        power = per_mirror(b, grid)
        independent = independent_intercept(b, s.model.rec)
        powers[kind] = dict(on=mask, int_kw=power*mask, abs_kw=.95*power*mask, cdf_kw=independent*mask)
        assert abs(.00095*(power*mask).sum()-ref.iloc[idx].absorbed_mw)<1.e-8
    a, c = s.mask
    group = np.select([a & c, a, c], ["both", "aps", "center"], default="off")
    table = pd.DataFrame(dict(id=s.model.field.ids, kks=s.kks, sector=NAMES[s.sector], group=group,
                              **{k+"_"+role:arr for role,values in powers.items() for k,arr in values.items()}))
    table["delta_mw"] = (table.abs_kw_aps-table.abs_kw_center)*.001
    csv_out(OUT/"mirror_power_delta.csv", table)
    csv_out(OUT/"baseline_stages.csv", stages)
    split = table.groupby("group").agg(count=("id","size"), delta_mw=("delta_mw","sum"),
                                        aps_kw=("abs_kw_aps","mean"), center_kw=("abs_kw_center","mean"))
    diff = ref.absorbed_mw.diff().abs().iloc[-1]
    assert abs(split.delta_mw.sum()-diff)<1.e-8
    info = dict(id="B00", note=NOTE, signature=s.signature, coordinates=geometry_result,
                delta=diff, relative=100*diff/ref.absorbed_mw.iloc[1],
                split=split.to_dict("index"), closure_mw=split.delta_mw.sum()-diff,
                independent_int_mw={k:table["cdf_kw_"+k].sum()/1000 for k in powers})
    print(info,flush=True)
    write_json(OUT/"baseline_summary.json", info)
    return s, records


def dynamic_checks(s, rows):
    df = pd.read_csv(BASE/"dynamic.csv",converters={k:float for k in ("azimuth_deg","z_m",
                "sun_el_deg","sun_az_deg","sky_dni_w_m2","cloud_x","cloud_y")})
    resp = pd.read_csv(BASE/"response_audit.csv")
    with np.load(BASE/"replay.npz") as arr:
        masks = np.unpackbits(arr["masks"][:,1],axis=1,count=s.n).astype(bool)
    cleared = int(df.index[(df.scenario == "sudden") & (df.seconds == 300)][0])
    grid = s.grids[1]

    def check(idx, pt, action, name, ref, temp=None):
        row = df.loc[idx]
        pose = s.pose.copy()
        pose[list(NAMES).index(row.panel)] = df.loc[pt,["azimuth_deg","z_m"]].to_numpy(float)
        dni = np.full(s.n, row.sky_dni_w_m2)
        if row.cloud_active:
            d = np.linalg.norm(s.model.field.xyz[:,:2]-[row.cloud_x,row.cloud_y],axis=1)
            w = np.clip(.5+(row.cloud_radius-d)/row.cloud_edge,0.,1.)
            dni *= 1.-(1.-row.cloud_transmittance)*w*w*(3.-2.*w)
        b = s.beams(pose, sun.sun_vector(row.sun_el_deg,row.sun_az_deg),dni)
        q = incident(b,grid,masks[action])
        details = dict(experiment="B00", inputs="complete", sec=row.seconds, grid="384×96",
                       **location(grid,int(q.argmax())), mask_id=key(masks[action]), notice=NOTE,
                       reason="诊断组合，来自同一联合动作" if temp else "全程最大值，显示舍入",
                       check_pass=q.max()<=950, peak_kw=q.max(), check_remaining=950-q.max())
        rows.append(dict(item=name, reference=ref, computed=q.max()/10, delta=q.max()/10-ref,
                         unit="%", **details))
        if temp is not None:
            r = resp[(resp.command==name)&(resp.delay_s==(0 if name=="aps" else 15))]
            rr = r.loc[r.peak_c.idxmax()]
            assert abs(q.max()/1000-rr.initial_afd_ratio)<1.e-8
            rows.append(dict(item=name+"_outlet",reference=temp,computed=rr.peak_c,delta=rr.peak_c-temp,
                             unit="℃",outlet_time_s=row.seconds+rr.time_from_clear_s,
                             outlet_panel="W8" if rr.peak_a_c>=rr.peak_b_c else "E8", **details))
        else:
            assert abs(q.max()/1000-row.dynamic_fine_afd_ratio)<1.e-8
    for scene, ref in [("moving",94.07),("sudden",93.96)]:
        idx = df[df.scenario==scene].dynamic_fine_afd_ratio.idxmax()
        check(idx,idx,idx,scene,ref)
    for name,i,j,ratio,t in [("hold",1,1,132.965,583.047),("aim_only",0,1,129.362,582.810),
                             ("mask_only",1,0,95.010,564.948),("aps",0,0,93.859,564.946)]:
        check(cleared,cleared-i,cleared-j,name,ratio,t)
    csv_out(OUT/"baseline.csv",rows)
    print(pd.DataFrame(rows)[["item","unit","reference","computed","delta","sec","panel","z_m"]].to_string(index=False))


def main():
    with threadpool_limits(limits=1):
        dynamic_checks(*reproduce())


if __name__ == "__main__":
    main()
