"""Numerical and integration acceptance tests for the offline Hami V3 APS study."""
from __future__ import annotations

import itertools
import json
from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from cspaps.hami import (Beams, PATH_INDEX, RATED_FLOW, salt_temperatures, SALT_CP_J_KG_K)
from cspaps.hami_v3.common import OUT,BASE,CASE,snapshot,incident,heat,means,masked,allowed,MASS,key
from cspaps.hami_v3.afd import (ALL,BOOK,resolve,preset,profile,metrics,audit,incident_basis,
                              physical_factor,line_example,parse_table)
from cspaps.hami_v3.event_audit import (duration,integrate_power,evaluate_cells,supports,
                                      interval_union,experiment)
from cspaps.hami_v3.event_library import Library,WINDOW
from cspaps.hami_v3.transient import advance,Trial,EventClock,dispatch
from cspaps.hami_v3.events import tested_intervals as passing_intervals
from cspaps.hami_v3.assignment import solve,small_test,selected
from cspaps.hami_v3.static import sector_maps,group_pick,field_maps,verify
from cspaps.hami_v3.jobs import read,scenario_preview,page,batch,run_path
from cspaps.hami_v3.capacity import normalise

@pytest.fixture(scope="module")
def s():
    if not CASE.is_file() or not (BASE/"replay.npz").is_file():
        pytest.skip("B00 site data not present")
    return snapshot()


@pytest.fixture(scope="module")
def lib(s):
    folder=OUT/"static"/"B-S3-P0"
    if not (folder/"static.npz").is_file():
        pytest.skip("Run V3 scan first")
    return Library(s,resolve("S3-P0"),folder)


@pytest.mark.parametrize(("name","bottom","middle","top"),[
    ("S3-P0",1000,1000,1000),("S1-P3",630,735,630),("S2-P3",765,892.5,765),
    ("S3-P3",900,1050,900),("S4-P3",1035,1207.5,1035),("S5-P3",1170,1365,1170)])
def test_six_presets(name,bottom,middle,top):
    sc=resolve(name)
    np.testing.assert_allclose(sc.shape(0,[0,.5,1]),[bottom,middle,top],rtol=1.e-14)
    assert scenario_preview(name)["sample"]["limit"]==pytest.approx(middle)


@pytest.mark.parametrize("p",["P0","P1","P2","P3","P4"])
def test_physical_mean_and_mesh_independence(p):
    from scipy.integrate import quad
    u=np.linspace(0,1,1001)
    levels=[resolve(f"S{i}-{p}").shape(0,u) for i in range(1,6)]
    assert np.all(np.diff(levels,axis=0)>0)
    assert quad(lambda v:profile(p,v,.1),0,1)[0]==pytest.approx(1)
    assert np.all(profile(p,u,0)==1)
    np.testing.assert_allclose(profile("P1",u,.1),profile("P2",1-u,.1))
    bands=[(0,.25,1),(.5,1,2)]
    expected=(quad(lambda v:profile(p,v,.1),0,.25)[0]+2*quad(lambda v:profile(p,v,.1),.5,1)[0])/1.25
    assert physical_factor(p,.1,bands)==pytest.approx(expected)
    partial=resolve(preset("S3-"+p,bands={"E1":bands}))
    assert partial.shape(0,.75)==pytest.approx(profile(p,.75,.1)*1000/expected)


def test_margins_not_rounded():
    sc=resolve("S3-P0")
    series=[937.999999999,938,938.000000001,950,950.1,1000,1000.000001]
    m=metrics(series,np.full(len(series),1000.),sc)
    np.testing.assert_array_equal(m["work_over"],[False,False,True,True,True,True,True])
    np.testing.assert_array_equal(m["check_over"],[False,False,False,False,True,True,True])
    np.testing.assert_array_equal(m["afd_over"],[False]*6+[True])
    v=audit([1226.7],[1300],resolve("S5-P0"))
    assert v["check_pass"] and not v["work_pass"] and v["afd_pass"]
    for q,ok in [([0.],True),([1.e-30],False)]:
        p=audit(q,[0.],sc)
        assert p["check_pass"]==ok and p["check_ratio"] is None


def test_mismatched_maxima_and_seam(s):
    data=line_example()
    assert [(r["left"],r["check_over"]) for r in data]==[(-5,True),(45,False)]
    m=audit([860,1000],[900,1100],resolve("S3-P1"))
    assert m["q_cell"]==1 and m["check_ratio_cell"]==0
    sc=resolve(preset("S1-P3",scope=["E1"]))
    assert sc.query("W1",.5)["limit"]==1000
    assert sc.query("E1",.5)["limit"]==735
    assert sc.query("E2",0)["limit"]==1000
    for g in s.grids:
        L=sc.grid(g,s.model.rec)
        assert np.all(L[g.panel!=0]==1000)
        assert not audit(np.where(g.panel==15,951.,0.),L,sc,g)["check_pass"]
        assert sc.query("E1",.75)["limit"]==pytest.approx(708.75)
    assert not sc.query("E10",.5)["valid"]


@pytest.mark.parametrize("x",[-1,np.inf,np.nan])
def test_invalid_values_rejected(x):
    with pytest.raises(ValueError):
        metrics([0.],[x],resolve("S3-P0"))
    with pytest.raises(ValueError):
        resolve(preset(beta=x))
    with pytest.raises(ValueError):
        resolve(preset(source="approved"))
    with pytest.raises(ValueError):
        resolve(preset(unit="W/m2"))
    with pytest.raises(ValueError):
        resolve(preset(preset_version="unknown"))
    with pytest.raises(ValueError):
        resolve({"source":"synthetic"})
    assert resolve({"schema":"hami-legacy-0.9","incident_afd_kw_m2":1000}).cfg["migration"]
    assert incident_basis([950],"absorbed",.95)[0]==pytest.approx(1000)
    with pytest.raises(ValueError):
        incident_basis([950],"absorbed",.95,"tube_wall")


def test_custom_table_coverage_metadata_and_prohibition():
    hdr="panel,u,value,type,unit,forbidden\n"
    body="E1,0,0,absolute,kW/m2,true\nE1,.25,900,absolute,kW/m2,\nE1,.75,1100,absolute,kW/m2,\nE1,1,1150,absolute,kW/m2,\n"
    sc=resolve(preset("S1-P3",source="csv",scope="E1",csv=hdr+body))
    assert sc.kind=="absolute" and sc.query("E1",.5)["limit"]==pytest.approx(1000)
    assert sc.query("E1",0)["limit"]==0 and not sc.query("E1",1.00001)["valid"]
    for invalid in (body.replace("true","false"),body.replace("absolute","",1),
                    body.replace("kW/m2","W/m2"),body.replace(".75",".25"),
                    body.replace("E1,1,","E1,.95,"),body.replace("E1,0,","E1,.1,")):
        with pytest.raises(ValueError):
            parse_table(hdr+invalid,["E1"])
    norm=resolve(preset("S1-P3",source="csv",scope="E1",
                 csv=hdr+"E1,0,1,shape,1,\nE1,1,3,shape,1,\n"))
    assert norm.query("E1",.5)["limit"]==pytest.approx(700)


def test_state_modifier_domain():
    sc=resolve(preset(state_modifier="combined"))
    value=sc.query("W8",.5,temp=427.5,flow=213.4)
    assert value["limit"]==pytest.approx(902.5)
    assert value["check"]==pytest.approx(857.375)
    assert not sc.query("W8",.5,temp=600,flow=213.4)["valid"]
    assert not sc.query("E1",.5,temp=np.nan,flow=213.4)["valid"]
    assert not sc.query("E1",.5,temp=310,flow=0.)["valid"]
    assert not sc.query("E1",.5,temp=427.5,flow=427)["valid"]
    assert sc.summary(0)["base_only"]
    zero=resolve(preset(state_modifier="combined",thermal=dict(a=0,b=0)))
    np.testing.assert_array_equal(zero.correction(350.,213.4),np.ones(16))
    assert resolve("S3-P0").query("W8",.5,temp=600.,flow=0.)["limit"]==1000.


def test_single_target_mip_and_status():
    assert max(abs(x["residual"]) for x in small_test())<1.e-8
    f=np.ones((4,2,3))
    p=np.ones((4,2))
    lim=np.full(3,2.)
    solution=solve(f,p,lim)
    assert selected(solution.choice,f,p)[1]==pytest.approx(2)
    assert (solution.choice>=0).sum()==2
    assert solve(f,p,lim,seconds=0).status=="timeout_with_incumbent"
    with pytest.raises(ValueError,match="background_infeasible"):
        solve(f,p,-lim)
    with pytest.raises(ValueError,match="missing_data"):
        solve(f,p,lim*np.nan)


def test_kks_alignment_full_field_and_no_duplicate_background(s):
    df=pd.DataFrame({"controller_kks":["b","a","c"],"remark":["","","待定"]})
    status=pd.DataFrame({"controller_kks":["a","b","c"],"available":[0,1,1]})
    np.testing.assert_array_equal(allowed(df,status),[True,False,False])
    g=s.grids[0]
    b=s.beams()
    all_off=np.zeros(s.n,bool)
    assert np.count_nonzero(incident(b,g,all_off))==0
    mask=s.mask[0]
    bg=mask&(s.sector!=0)
    e1=mask&(s.sector==0)
    background=incident(b,g,bg)
    np.testing.assert_array_equal(incident(b,g,bg|all_off),background)
    np.testing.assert_allclose(background+incident(b,g,e1),incident(b,g,mask),atol=1.e-8)
    w1=heat(incident(b,g,e1),g)
    assert w1[15]>0 and salt_temperatures(w1,RATED_FLOW)[1,-1]>290.
    matrix=sector_maps(s,b,mask,g)
    np.testing.assert_allclose(normalise(matrix,1).sum(axis=1),1)
    assert np.all(np.isnan(normalise(np.zeros((2,2)),0)))
    np.testing.assert_allclose(matrix.sum(axis=0),incident(b,g,mask),atol=1.e-8)
    s2=replace(s,available=~e1)
    b,maps=field_maps(s2,s.pose)
    sc=resolve("S3-P0")
    q,on,_=group_pick(s2,sc,b,maps,sc.grid(g,s.model.rec),[RATED_FLOW]*2)
    assert not (on&e1).any()
    with pytest.raises(ValueError,match="不可用"):
        verify(s2,sc,b,mask,np.full((2,8),300),[RATED_FLOW]*2)


def test_thermal_zoh_and_integrals(s):
    p=heat(incident(s.beams(),s.grids[0],s.mask[0]),s.grids[0])
    flow=np.array([410.,420.])
    t0=salt_temperatures(p,flow)
    t=np.repeat(t0[None],5,axis=0)
    res,_=advance(t,flow,flow,.8,MASS,p,p,PATH_INDEX,16,8.)
    np.testing.assert_allclose(res[-1],t,atol=1.e-10)
    res,_=advance(t,flow,flow,.8,MASS,p,p,PATH_INDEX,1,15.)
    assert integrate_power(np.array([0,15]),np.array([300.,300.]))==pytest.approx(1.25)
    assert integrate_power(np.array([0,1,1,2]),np.array([0.,0.,3600.,3600.]))==pytest.approx(1.)
    assert duration(np.array([0.,1.,1.,2.]),np.array([-1.,1.,-1.,1.]))==pytest.approx((1.,.5,2.))


def test_cell_duration_union_and_ramp_dominance():
    t=np.array([0.,1.,2.])
    dt=np.r_[0.,np.diff(t)]
    x=t/2
    shape=np.array([100.,100.,200.])
    q0=np.array([99.,0.,80.])
    q1=np.array([0.,99.,60.])
    panels=np.array([0,0,0],int)
    ids=supports(q0,q1,shape,panels,.95,1.,1.)
    total=np.zeros(3)
    res,_,a,b=evaluate_cells(t,x,dt,np.ones((3,16)),q0,q1,shape,panels,ids,
                             .938,.95,total,np.zeros(3))
    assert interval_union(t,dt,a[0],b[0])[0]==pytest.approx(16/99)
    assert total.max()==pytest.approx(8/99)
    np.testing.assert_allclose(res[:,0],[99,70,99])
    ranges=passing_intervals([dict(delay=d,passed=d in (0,1,5)) for d in (0,1,2,5)])
    assert len(ranges)==2 and ranges[0]["above_fail"]==2 and ranges[1]["below_fail"]==2


def test_action_timing_refusal_ack_and_timeout(lib):
    tr=Trial(delay=1.)
    normal=experiment(lib,tr,"normal",True)
    r=normal["summary"]
    assert r["first_over_s"]==0 and r["too_late"] and r["first_effective_s"]>1.2
    df=normal["timeline"]
    first=df[df.time_s==r["first_effective_s"]]
    assert first.peak_kw.iloc[0]>1000 and first.peak_kw.iloc[-1]<950
    assert r["over_s"]==pytest.approx(r["first_effective_s"])
    assert np.allclose(normal["salt"][first.index[0]],normal["salt"][first.index[-1]])
    ack=experiment(lib,replace(tr,lost_ack=True),"ack")
    assert ack["summary"]["missing_ack"] and not ack["summary"]["passed"]
    batch=next(m for m in ack["run"].movements if m["missing_ack"])
    assert batch["executed"]>0 and batch["ack_s"] is None
    for flagged,attr in [(replace(tr,refuse=.05),"refused"),(replace(tr,timeout=True),"timeouts"),
                         (replace(tr,delay=20),"busy_cycles")]:
        result=experiment(lib,flagged,"exception")
        assert result["summary"][attr]>0 and not result["summary"]["passed"]
        t=result["timeline"].time_s.to_numpy()
        assert t[0]==-60 and t[-1]==240 and np.min(np.diff(t))>=0 and np.max(np.diff(t))<=.50001


def test_static_dynamic_equilibrium_and_cellwise_audit(lib):
    result=experiment(lib,Trial(strategy="D0",clear_start=True),"steady")
    assert result["summary"]["passed"]
    np.testing.assert_allclose(result["salt"][-1,2],lib.static_temp,atol=1.e-9)
    assert result["summary"]["energy_mwh"]==pytest.approx(lib.thermal[result["run"].active.number,1].sum()/12)
    for j,g in enumerate(lib.s.grids):
        q=result["run"].active.flux[j][1]
        assert result["grids"][j]["ratio"]==pytest.approx(audit(q,lib.shape[j],lib.sc,g)["afd_ratio"])
    baseline=experiment(lib,Trial(strategy="D3",ideal=True),"ideal")
    assert baseline["summary"]["passed"] and baseline["summary"]["first_effective_s"]==0


def test_offline_replay_and_isolated_batch(s,tmp_path):
    rows=batch({"scenarios":[preset("S3-P0",initial_state="fixed_old"),preset(beta=np.nan),
                             preset("S1-P3",initial_state="fixed_old")]},tmp_path)
    assert rows[0]["feasible"] and rows[1]["error"]=="ValueError" and not rows[2]["feasible"]
    assert rows[0]["mask_id"]==rows[2]["mask_id"]
    for row in (rows[0],rows[2]):
        root=run_path(row["experiment"],tmp_path)
        data=read(root/"result.json")
        assert data["summary"]["scenario_id"]==row["scenario_id"]==data["config"]["afd"]["id"]
        assert data["dual"]==line_example()
        assert "模拟 AFD，仅用于研究，未经哈密厂方核准" in (root/"replay.html").read_text()
        with np.load(root/"static.npz") as arr:
            np.testing.assert_array_equal(data["frames"][0]["L"],arr["l0"])


def test_dynamic_cross_scenario_records():
    paths=sorted((OUT/"validation"/"cross").glob("*/*/event.json"))
    if len(paths)<3:
        pytest.skip("Run UI/CLI cross-scenario acceptance first")
    events=[read(p) for p in paths]
    by_key={(r["scenario"],r["initial"]):p.parent for r,p in zip(events,paths)}
    source=by_key["S3-P0","recompute_static"]
    old=by_key["S1-P3","fixed_old"]
    new=by_key["S1-P3","recompute_static"]
    assert read(old/"event.json")["initial_over"]
    assert not read(new/"event.json")["initial_over"]
    with np.load(source/"control_library.npz") as a,np.load(old/"control_library.npz") as b,np.load(new/"control_library.npz") as c:
        np.testing.assert_array_equal(a["masks"][0],b["masks"][0])
        np.testing.assert_array_equal(a["initial_temp"],b["initial_temp"])
        np.testing.assert_array_equal(a["initial_flow"],b["initial_flow"])
        assert not np.array_equal(a["masks"][0],c["masks"][0])


def test_missing_thermal_preview_and_measured_sensitivity():
    spec=preset(state_modifier="combined")
    base=scenario_preview(spec)
    assert base["base_only"] and not base["sample"]["valid"]
    assert base["sample"]["limit"]==1000
    sample=scenario_preview(spec,state={"temperature":427.5,"flow":213.4})
    assert not sample["base_only"] and sample["sample"]["check"]==pytest.approx(857.375)
    with pytest.raises(ValueError):
        scenario_preview(spec,state={"temperature":580,"flow":213.4})


def test_extended_clock_preserves_boundary_and_lookahead(lib):
    from cspaps.hami_v3.event_audit import audit_run, first_prevention
    tr=Trial(strategy="D0",phase=0,clear_start=True)
    run=EventClock(lib,tr,"T-continue").run()
    old=audit_run(run)
    end=run.temp.copy()
    assert old["summary"]["initial_mask"]==lib.static_mask.sum()
    assert old["summary"]["initial_id"]!=lib.initial_id
    clock=run.extend(300)
    ext=audit_run(clock)
    assert ext["summary"]["window_s"]==360
    assert [d["sample_s"] for d in clock.decisions].count(240.)==1
    np.testing.assert_array_equal(ext["salt"][:len(old["salt"])],old["salt"])
    np.testing.assert_allclose(end,run.temp,atol=1.e-9)
    assert ext["summary"]["energy_mwh"]==pytest.approx(old["summary"]["energy_mwh"]*1.2)
    ds=[dict(sample_s=-45,cycle=0,decision_input=0,observed=0),
        dict(sample_s=-15,cycle=2,decision_input=1,observed=0)]
    ms=[dict(cycle=0,leave_s=-42.,executed=2),dict(cycle=2,leave_s=-12.,executed=12)]
    assert first_prevention(ds,ms,"D3",0)==-12
    assert first_prevention(ds,ms,"D4",.4)==-42


def test_background_limit_is_independent_of_target_thermal_domain():
    sc=resolve(preset('S1-P3',scope='E1',state_modifier='combined'))
    assert sc.query('W1',.5)['limit']==1000.
    assert sc.query('W1',.5)['dominant']=='background/S3-P0'
    assert not sc.query('E1',.5,temp=566.,flow=426.8)['valid']
    c,valid=sc.correction_array(np.full(16,566.),np.array([426.8,426.8]))
    assert not valid[0] and valid[1:].all() and np.isnan(c[0]) and np.all(c[1:]==1)
    for invalid in ([],[1.,2.,3.],[[0,.8,1],[.7,1,1]]):
        with pytest.raises(ValueError):
            physical_factor('P3',.1,invalid)


def test_dynamic_partial_invalid_keeps_other_screen_violation(lib):
    from cspaps.hami_v3.event_audit import optical_audit
    from cspaps.hami_v3.transient import catalogue
    f=catalogue(lib,0)
    t=np.array([0.,1.])
    c=np.ones((2,16))
    c[:,15]=np.nan
    summary,trace,_=optical_audit(lib,{0:f},t,np.ones(2),np.zeros(2,int),c)
    assert np.isnan(trace['max_check']).all()
    assert trace['check_over'].all() and (trace['known_max_check']>1).all()
    assert summary['known_over_during_invalid']
    assert summary['over_s']==pytest.approx(1.)
    assert summary['invalid_s']==pytest.approx(1.)


def test_dynamic_pruning_matches_every_cell_at_both_limits():
    rng=np.random.default_rng(20261218)
    sc=resolve('S1-P3')
    panels=np.repeat(np.arange(16),40)
    n=len(panels)
    u=rng.uniform(0,1,n)
    shape=sc.shape(panels,u)
    shape[2]=0.
    low=rng.uniform(180.,700.,n)
    high=rng.uniform(500.,870.,n)
    x=np.linspace(0.,1.,41)
    dt=np.r_[0.,np.diff(x)]
    corr=rng.uniform(.82,1.,(len(x),16))
    keep=supports(low,high,shape,panels,sc.check,.82,1.)
    expected=low+(high-low)*x[:,None]
    expected[-1]=high
    lim=shape*corr[:,panels]
    total=np.zeros(n)
    actual,_,a,b=evaluate_cells(x,x,dt,corr,low,high,shape,panels,keep,sc.work,sc.check,
                                total,np.zeros(n))
    np.testing.assert_allclose(actual[:,0],expected.max(axis=1))
    ratio=np.divide(expected,lim,where=lim>0,out=np.full(expected.shape,-np.inf))
    np.testing.assert_allclose(actual[:,1],ratio.max(axis=1))
    np.testing.assert_allclose(actual[:,2],(expected-sc.check*lim).max(axis=1))
    np.testing.assert_allclose(actual[:,3],(expected-lim).max(axis=1))
    assert total[2]==pytest.approx(1.)
    assert interval_union(x,dt,a[0],b[0])[0]==pytest.approx(1.)


def test_frozen_scenario_does_not_follow_caller_mutations():
    spec=preset('S3-P3',scope=['E1'],bands={'E1':[[0,1,1]]},thermal={'a':.1})
    sc=resolve(spec)
    spec['bands']['E1'][0][1]=.25
    spec['thermal']['a']=.5
    spec['scope'].append('W1')
    assert sc.cfg['bands']['E1'][0][1]==1
    assert sc.cfg['thermal']['a']==.1
    assert sc.panels==('E1',)
    assert resolve(sc.cfg).id==sc.id


def test_replay_uses_recorded_decision_times(lib):
    tr=Trial(strategy="D3",delay=1)
    delays={i:(.21,.17) for i in range(60)}
    run=EventClock(lib,tr,'T-clock',latencies=delays).run()
    for row in run.decisions:
        if row['status']!='busy_hold':
            assert row['solve_s']==.21 and row['verify_s']==.17
            assert row['verify_end_s']-row['arrived_s']==pytest.approx(.38)
    for b in run.movements:
        assert b['leave_s']-b['sent_s']==pytest.approx(tr.delay+tr.comm)


def test_replay_distinguishes_refined_events_without_parents():
    from cspaps.hami_v3.recovery_ui import trial_setup
    root=OUT/'recovery'/'E-S5-P3'
    for f in sorted(root.glob("*/summary.json")):
        if read(f)["parent"] is None:
            group,src,meta,times=trial_setup(f.parent.name)
            assert group.name=='E-S5-P3' and src['experiment']==f.parent.name
            assert src['library_id']==meta['library'] and 0 in times
            break
    else:
        pytest.skip('需要先执行 recovery 加密')


def test_rescan_preserves_published_catalogue(tmp_path, monkeypatch):
    from cspaps.hami_v3 import sweep
    monkeypatch.setattr(sweep, "OUT", tmp_path)
    monkeypatch.setattr(sweep, "STATIC", tmp_path / "static")
    run = tmp_path / "static" / "B-S1-P3"
    run.mkdir(parents=True)
    (run / "summary.json").write_text('{"experiment":"B-S1-P3"}')
    (run / "checksums.json").write_text('{}')
    (run / "config.json").write_text('{"experiment":"B-S1-P3"}')
    sweep.collect()
    for name in ("afd_comparison.csv", "afd_scenarios.csv"):
        assert pd.read_csv(tmp_path / name).experiment.tolist() == ["B-S1-P3"]
        (tmp_path / name).write_text("published\n")
    (tmp_path / "manifest.json").write_text("{}")
    sweep.collect()
    for name in ("afd_comparison.csv", "afd_scenarios.csv"):
        assert (tmp_path / name).read_text() == "published\n"
        assert pd.read_csv(tmp_path / "static" / name).experiment.tolist() == ["B-S1-P3"]


def test_local_bundle_keeps_report_links_and_blocks_stale_results(tmp_path):
    from zipfile import ZipFile
    from cspaps.hami_v3.bundle import build
    from cspaps.hami_v3.common import sha
    (tmp_path / "report.html").write_text('<a href="test.csv">table</a><a href="#top">up</a>')
    (tmp_path / "test.csv").write_text("experiment\nB00\n")
    (tmp_path / "manifest.json").write_text(json.dumps({
        "source_sha256": {}, "input_sha256": {}, "result_sha256": {"test.csv": sha(tmp_path / "test.csv")}
    }))
    output = build(tmp_path)
    with ZipFile(output) as bundle:
        assert bundle.testzip() is None
        assert "test.csv" in bundle.namelist()
        assert sha(tmp_path / "test.csv") in bundle.read("SHA256SUMS").decode()
    prev = sha(output)
    (tmp_path / "test.csv").write_text("changed")
    with pytest.raises(ValueError, match="test.csv"):
        build(tmp_path)
    assert prev == sha(output)
