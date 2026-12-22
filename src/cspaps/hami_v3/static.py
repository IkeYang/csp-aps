"""Static APS: coordinated 28-pose library, shared masks, strict full-circle verification."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import time
import numpy as np
import pandas as pd

from cspaps.hami import (RATED_FLOW, PATH_INDEX, SALT_OUTLET_DESIGN_C, SALT_INLET_C, Beams,
                         salt_temperatures, optimize_load, branch_caps, N_GROUPS)
from cspaps.hami_study import static_patterns
from .afd import audit, metrics, ALL
from .common import (NAMES, NOTE, GRIDS, key, heat, means, incident, masked, csv_out,
                     write_json, location, subset)


@dataclass
class Pick:
    pose: np.ndarray
    on: np.ndarray
    q: np.ndarray
    outlets: np.ndarray
    power: float
    label: str
    history: list
    initial: str = "recompute_static"


def field_maps(s, pose, vector=None, dni=None):
    b = s.beams(pose,vector,dni)
    b = masked(b,s.available)
    return b,b.grouped(s.grids[0],s.model.group,N_GROUPS)


def group_pick(s, scenario, b, maps, limits, flows, transient=None, reserve=0.):
    """Use the original group LP and integer repair with local limits in W/m².

    The working factor is put directly into the grid. The tiny scaling below
    cancels the legacy solver's *additive* margin, avoiding double derating.
    """
    from cspaps.hami import GRID_RESERVE
    model = s.model
    legacy = 1-model.case.aps.safety_margin-GRID_RESERVE
    if not 0<=reserve<1:
        raise ValueError("额外预留必须介于 0 和 1 之间")
    goal = limits*1000*scenario.work*(1-reserve)
    if not np.isfinite(goal).all() or (goal<0).any():
        raise ValueError("工作线无效")
    # A forbidden point requires zero incident energy. Remove contributing beams
    # before solving instead of feeding a zero denominator to the legacy LP.
    allowed = s.available.copy()
    if (goal==0).any():
        for chunk in np.array_split(np.flatnonzero(goal==0),max(1,int(np.ceil((goal==0).sum()/32)))):
            allowed &= ~(b.at(s.grids[0],chunk)>0).any(axis=1)
        b=masked(b,allowed)
        maps=b.grouped(s.grids[0],model.group,N_GROUPS)
    import copy
    work=copy.copy(model)
    work.grid=replace(model.grid,limit=np.where(goal>0,goal/legacy,1.))
    plan=optimize_load(maps,work.grid,flows,model.case.aps.safety_margin,transient=transient)
    q,mask=work.operate(b,maps,flows,plan,transient)
    mask &= allowed
    if not np.all(allowed):
        if getattr(model, "review", None):
            b = b.joint(model.case,model.field.xyz,mask,model.review)
        q=incident(b,s.grids[0],mask)*1000
    return q/1000,mask,plan


def eligible(s, sc, pose, b, maps, label, flows, *, initial=None):
    g=s.grids[0]
    t = sc.cfg["thermal"]
    temp = np.full(16,290.) if initial is None else initial.copy()
    history=[]
    shape=sc.shape(g.panel,(g.cell_z-s.model.rec.bottom)/s.model.rec.height)
    limits=shape*sc.correction(temp,flows)[g.panel]
    for iteration in range(1,t["iterations"]+1):
        q,mask,plan=group_pick(s,sc,b,maps,limits,flows)
        power=heat(q,g)
        outlets=salt_temperatures(power,flows)
        new=means(outlets)
        updated=shape*sc.correction(new,flows)[g.panel]
        diff=np.abs(updated-limits).max()
        dt=np.abs(new-temp).max()
        k=int(np.argmax(q-updated*sc.check))
        conv = sc.modifier=="off_fixed" or (diff<=t["tol_limit_kw"] and dt<=t["tol_temperature_c"])
        history.append(dict(iteration=iteration,max_change_kw=diff,max_change_c=dt,
                            excess_kw=q[k]-updated[k]*sc.check,**location(g,k),
                            stop="fixed" if sc.modifier=="off_fixed" else ("converged" if conv else "iterate"),
                            plan_id=key(mask,pose),lp_mw=plan.power))
        if conv:
            if (q>updated*sc.check).any() or (outlets[:,-1]>SALT_OUTLET_DESIGN_C).any():
                return None,history,"candidate_failed"
            return Pick(pose,mask,q,outlets,float(power.sum()),label,history), history,"candidate"
        # A nonincreasing envelope avoids oscillation of adjacent integer masks.
        # Stop on changes in the physical values, separately from the envelope.
        if iteration==1:
            envelope=limits
        limits=np.minimum(envelope,updated)
        envelope=limits
        if iteration>=2 and dt<=t["tol_temperature_c"] and len(history)>=2:
            if history[-1]["plan_id"]==history[-2]["plan_id"]:
                history[-1].update(stop="stable_integer_verified",max_change_kw=0.,
                                   envelope_gap_kw=float(np.abs(updated-limits).max()))
                if np.all(q<=updated*sc.check) and np.all(outlets[:,-1]<=SALT_OUTLET_DESIGN_C):
                    return Pick(pose,mask,q,outlets,float(power.sum()),label,history), history,"candidate"
        temp=new
    history[-1]["stop"]="budget"
    return None,history,"thermal_iteration_limit"


def verify(s,sc,b,mask,outlets,flows,*,seconds=0.,grids=None):
    if np.any(mask & ~s.available):
        raise ValueError("镜单包含不可用 KKS")
    checks=[]
    fields=[]
    from .witness import combine, inspect
    temp=means(outlets)
    chosen = s.grids if grids is None else tuple(grids)
    for g in chosen:
        q=incident(b,g,mask)
        limits=sc.grid(g,s.model.rec,temp,flows)
        measured=audit(q,limits,sc,g,seconds)
        measured.update(grid="×".join(map(str,g.shape[::-1])),power_mw=heat(q,g).sum(),
                        intercepted_mw=q.sum()*g.cell_area/1000,
                        raw_min_kw=limits.min(),raw_max_kw=limits.max(),limits_id=key(limits))
        checks.append(measured)
        fields.append((q,limits))
    other = inspect(s, sc, b, mask, temp, flows, chosen, [f[0] for f in fields])
    for row in checks:
        combine(row, other)
    return checks,fields


def repair_spots(s, sc, c, b, flows, checks, fields, *, budget=8):
    """Feedback of a violated point to a whole-mirror cut, then all grids again.

    This is a feasible-solution heuristic, never an infeasibility certificate.
    A zero capacity removes every strictly positive contributor at that point.
    """
    from ..receiver import surface_normal, surface_point
    from .witness import contributions
    from types import SimpleNamespace

    for _ in range(budget):
        worst = min(checks, key=lambda row: row["left"])
        if worst["check_pass"]:
            break
        az, h = np.array([worst["left_az_deg"]]), np.array([worst["left_z_m"]])
        at = SimpleNamespace(points=surface_point(s.model.rec, az, h), normals=surface_normal(az))
        f = contributions(masked(b,c.on), at, 0)
        order = np.flatnonzero(f > 0)
        if not len(order):
            break
        order = order[np.argsort(-f[order], kind="stable")]
        cap = max(0., f.sum()+worst["left"])
        # Refit to the working reserve after discovering the missed capacity.
        target = cap * sc.work / sc.check
        nkeep = np.searchsorted(np.cumsum(f[order[::-1]]), target, side="right")
        remove = order[:max(1, len(order)-nkeep)]
        mask = c.on.copy()
        mask[remove] = False
        if not mask.any():
            break
        if getattr(s.model, "review", None):
            b = b.joint(s.model.case,s.model.field.xyz,mask,s.model.review)
        q = incident(b, s.grids[0], mask)
        power = heat(q,s.grids[0])
        t = salt_temperatures(power, flows)
        note = dict(stop="spatial_cut", panel=worst["left_panel"], az_deg=float(az[0]),
                    z_m=float(h[0]), removed=len(remove), left=worst["left"])
        c = replace(c, on=mask, q=q, outlets=t, power=float(power.sum()), history=c.history+[note])
        checks,fields = verify(s,sc,b,mask,t,flows)
    return c, checks, fields


def solve_static(s,sc,flows=(RATED_FLOW,RATED_FLOW),*,initial=None,fixed=None,library=None):
    start=time.perf_counter()
    flows=np.broadcast_to(np.array(flows,float),(2,))
    histories=[]
    candidates=[]
    fixed_old=sc.cfg["initial_state"]=="fixed_old"
    if fixed_old:
        pose,mask=(s.pose,s.mask[0]) if fixed is None else fixed
        q=incident(s.beams(pose,on=mask),s.grids[0],mask)
        power=heat(q,s.grids[0])
        outlets=salt_temperatures(power,flows)
        candidates.append(Pick(pose,mask,q,outlets,float(power.sum()),"B00-frozen",[],"fixed_old"))
        histories.append(dict(label="B00-frozen",stop="stress_only"))
    else:
        labels,poses=static_patterns(s.model)
        for j,(label,pose) in enumerate(zip(labels,poses)):
            b,maps=field_maps(s,pose) if library is None else library[j]
            try:
                choice,history,status=eligible(s,sc,pose,b,maps,label,flows,initial=initial)
                histories.extend([dict(label=label,**item) for item in history])
                if choice is not None:
                    candidates.append(choice)
                else:
                    histories.append(dict(label=label,stop=status))
            except (ValueError, RuntimeError) as e:
                histories.append(dict(label=label,stop="candidate_failure",reason=str(e)))
    if not candidates:
        raise NoPlan(histories)
    ordered=sorted(candidates,key=lambda x:-x.power)
    solve_s=time.perf_counter()-start
    trials=[dict(label=c.label,power_mw=c.power,online=int(c.on.sum()),mask_id=key(c.on),
                 plan_id=key(c.on,c.pose),iterations=len(c.history)) for c in ordered]
    for rank,c in enumerate(ordered):
        b=s.beams(c.pose, on=c.on)
        checks,fields=verify(s,sc,b,c.on,c.outlets,flows)
        if not fixed_old and any(not r["check_pass"] for r in checks):
            previous = len(c.history)
            c, checks, fields = repair_spots(s,sc,c,b,flows,checks,fields)
            histories.extend(dict(label=c.label, **row) for row in c.history[previous:])
            trials[rank].update(repaired=len(c.history)>previous, power_mw=c.power,
                                online=int(c.on.sum()), mask_id=key(c.on), plan_id=key(c.on,c.pose))
        cold=np.all(c.outlets[:,-1]<=SALT_OUTLET_DESIGN_C)
        feasible=bool(all(ch["check_pass"] for ch in checks) and cold)
        trials[rank].update(audited=True,passed=feasible)
        if feasible or fixed_old:
            return c,checks,fields,trials,histories,solve_s,time.perf_counter()-start-solve_s
    raise NoPlan(histories+[dict(stop="no_candidate_passed_audit")])


class NoPlan(RuntimeError):
    def __init__(self,history):
        self.history=history
        reason=history[-1].get("reason",history[-1].get("stop","")) if history else ""
        super().__init__("本次候选与迭代预算内未找到通过方案。"+reason)


def sector_maps(s,b,on,g):
    return masked(b,on).grouped(g,s.sector,16)/1000


def write_static(s, sc, folder, experiment, flows=(RATED_FLOW,RATED_FLOW), *,
                 initial=None, fixed=None, library=None):
    folder=Path(folder)
    folder.mkdir(exist_ok=True,parents=True)
    metadata=dict(experiment=experiment,scenario_id=sc.id,scenario=sc.code,
                  source=sc.cfg["source"],version=sc.cfg["preset_version"],basis="incident",
                  severity=sc.cfg["severity"],profile=sc.cfg["profile"],beta=sc.cfg["beta"],
                  scope="|".join(sc.panels),background=sc.cfg["background"],modifier=sc.modifier,
                  initial=sc.cfg["initial_state"],input_id=s.signature,time=s.start.isoformat(),
                  dni=s.dni,notice=NOTE)
    write_json(folder/"config.json",dict(**metadata,afd=sc.info,flows=flows,
                                         initial_temp=initial,permission=dict(aim=ALL,dispatch=ALL,
                                         receiver=ALL,azimuth="own panel"),objective="max_absorbed_mw"))
    try:
        c,checks,fields,trials,histories,solve_s,verify_s=solve_static(
            s,sc,flows,initial=initial,fixed=fixed,library=library)
    except NoPlan as e:
        csv_out(folder/"iterations.csv",e.history)
        raise
    csv_out(folder/"iterations.csv",histories)
    csv_out(folder/"candidates.csv",trials)
    csv_out(folder/"grids.csv",checks)
    b=s.beams(c.pose, on=c.on)
    per_source=sector_maps(s,b,c.on,s.grids[0])
    raw={f"{name}{i}":arr for i,pair in enumerate(fields) for name,arr in zip(("q","l"),pair)}
    np.savez_compressed(folder/"static.npz",pose=c.pose,on=c.on,outlets=c.outlets,
                        per_source=per_source,flows=flows,**raw)
    q,limits=fields[0]
    active=np.where(c.on[:,None],c.pose[s.sector],np.nan)
    plan=key(c.on,c.pose)
    csv_out(folder/"mirrors.csv",dict(experiment=experiment,scenario_id=sc.id,plan_id=plan,
        id=s.model.field.ids,kks=s.kks,panel=NAMES[s.sector],available=s.available,online=c.on,
        az_deg=active[:,0],z_m=active[:,1],dni=s.dni,notice=NOTE))
    profiles=[]
    for p in range(16):
        values=sc.summary(p,means(c.outlets),flows)
        for j,u in enumerate(values["u"]):
            profiles.append(dict(experiment=experiment,scenario_id=sc.id,panel=ALL[p],u=u,
                z_m=s.model.rec.bottom+u*s.model.rec.height,
                **{name:values[name][j] for name in ("L","work","check")},unit="kW/m2",notice=NOTE))
    csv_out(folder/"curve.csv",profiles)
    worst=min(checks,key=lambda r:r["left"])
    ratio=max(checks,key=lambda r:r["check_ratio"] if r["check_ratio"] is not None else -1)
    failed=[]
    if not all(r["check_pass"] for r in checks):
        failed.append("local_AFD")
    if np.any(c.outlets[:,-1]>SALT_OUTLET_DESIGN_C):
        failed.append("outlet_temperature")
    summary=dict(**metadata,method="fixed_B00" if c.initial=="fixed_old" else "28_group_power",
                 plan_id=plan,mask_id=key(c.on),candidate=c.label,feasible=not failed,
                 reason="|".join(failed) or "pass", power_mw=c.power,
                 online=int(c.on.sum()),off=int((~c.on).sum()),removed=int((s.mask[0]&~c.on).sum()),
                 added=int((~s.mask[0]&c.on).sum()),peak_a_c=c.outlets[0,-1],peak_b_c=c.outlets[1,-1],
                 hot_panel=ratio["check_ratio_panel"] if ratio["check_ratio"] is not None else "",
                 hot_z=ratio.get("check_ratio_z_m"),hot_az=ratio.get("check_ratio_az_deg"),
                 max_check=ratio["check_ratio"],min_left=worst["left"],tight_panel=worst["left_panel"],
                 check_grid=ratio["grid"],solve_s=solve_s,verify_s=verify_s,elapsed_s=solve_s+verify_s,
                 stop="checked" if c.initial=="fixed_old" else "ranked_candidates",
                 candidate_count=len(trials),resolution="192×48 / 384×96 / 768×192")
    write_json(folder/"summary.json",summary)
    return summary
