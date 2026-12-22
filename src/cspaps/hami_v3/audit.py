"""Physical and numerical validation independent of catalogue selection."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from threadpoolctl import threadpool_limits

from cspaps.hami import (PATH_INDEX, SALT_CP_J_KG_K, SALT_INLET_C, SALT_OUTLET_DESIGN_C,
                         RATED_FLOW, SERIES_PATHS, salt_temperatures, outlet_peaks,
                         branch_caps, transient_budget, Beams, N_GROUPS)
from cspaps.receiver import surface_point,surface_normal,panel_of
from .common import (OUT,BASE,NAMES,GRIDS,NOTE,MASS,key,location,incident,heat,masked,subset,
                     csv_out,write_json,snapshot)
from .afd import resolve,audit,ALL,metrics,profile,physical_factor,preset
from .baseline import independent_intercept
from .capacity import old_moments,old_beam,capacity_audit,scope_suite,footprints
from .jobs import read
from .static import group_pick
from .events import EVENT
from .e1 import E1,Task,setup,responses,choose_groups,repair_by_loss,assignment_beams,reduce_problem

CP=SALT_CP_J_KG_K/1000.
AUDITS=OUT/"audits"


def initial_salt(s,scene,second):
    """Recreate all five independently propagated B00 states immediately before a frame."""
    src=pd.read_csv(BASE/"dynamic_series_temperatures.csv")
    src=src[(src.scenario==scene)&(src.operating_state=="dynamic")&(src.seconds<second)]
    prior=[None]*len(MASS)
    for ts,part in src.groupby("seconds"):
        p=part.set_index("panel").loc[NAMES].heat_mw.to_numpy()
        flow=part.groupby("branch").mass_flow_kg_s.first().to_numpy()
        prior=[salt_temperatures(p,flow,t,15.,m) for t,m in zip(prior,MASS)]
    return prior


def moving_sensitivity(s):
    df,masks=old_moments(s)
    i=df[df.scenario=="moving"].dynamic_fine_afd_ratio.idxmax()
    row=df.loc[i]
    sc=resolve("S3-P0")
    g=s.grids[0]
    b,pose,v,dni=old_beam(s,df,i)
    states=initial_salt(s,"moving",row.seconds)
    original_flow=np.array([row.flow_a_kg_s,row.flow_b_kg_s])
    rng=np.random.default_rng(20261218)
    # Controlled stress tests only. The unperturbed optical study has zero pointing bias.
    angle_error=rng.standard_normal((s.n,2))*.25e-3  # ray angle, not mirror-normal
    shifted=b.aim.copy()
    distance=np.linalg.norm(b.aim-s.model.field.xyz,axis=1)
    from cspaps.optics import image_plane_basis
    u,w=image_plane_basis(b.t)
    shifted+=distance[:,None]*(angle_error[:,0,None]*u+angle_error[:,1,None]*w)
    biased=shifted-s.model.field.xyz
    biased/=np.linalg.norm(biased,axis=1)[:,None]
    previous=np.array([df.loc[i-1].flow_a_kg_s,df.loc[i-1].flow_b_kg_s])
    desired=np.array([row.requested_a_kg_s,row.requested_b_kg_s])
    pump_slow=previous+np.clip(desired-previous,-.2*15,.2*15)
    jobs=[("M00",b,original_flow,"B00 原峰帧"),("M01",Beams(b.aim,b.t,b.sigma,b.power*1.01),
            original_flow,"入射场乘 1.01，光斑及限值固定"),
          ("M02",Beams(b.aim,b.t,b.sigma*.95,b.power),original_flow,"宽度 ×0.95"),
          ("M03",Beams(b.aim,b.t,b.sigma*1.05,b.power),original_flow,"宽度 ×1.05"),
          ("M04",Beams(shifted,biased,b.sigma,b.power),original_flow,"点偏差，各轴光线 0.25 mrad，种子 20261218"),
          ("M05",s.beams(pose,v,dni*1.03),original_flow,"DNI ×1.03"),
          ("M06",s.beams(pose,v,dni*.97),original_flow,"DNI ×0.97"),
          ("M07",b,pump_slow,"本帧泵速 0.2 kg/s²")]
    rows,all_grids,plans=[],[],{}
    for code,beam,flow,desc in jobs:
        limits=sc.grid(g,s.model.rec)
        for strategy in ("fixed","reselect"):
            eid=code+"-"+strategy
            on=masks[i]
            if strategy=="reselect":
                budget=np.concatenate([transient_budget(flow,t,15.,mass) for t,mass in zip(states,MASS)])
                try:
                    _,on,_=group_pick(s,sc,beam,beam.grouped(g,s.model.group,N_GROUPS),limits,flow,budget)
                except RuntimeError as exc:
                    rows.append(dict(experiment=eid,reason=str(exc),feasible=False))
                    continue
            grids=[]
            for j,grid in enumerate(s.grids):
                q=incident(beam,grid,on)
                result=audit(q,sc.grid(grid,s.model.rec),sc,grid,row.seconds)
                record=dict(experiment=eid,grid="×".join(map(str,GRIDS[j])),
                            intercepted_mw=q.sum()*grid.cell_area/1000,power_mw=heat(q,grid).sum(),
                            notice=NOTE,**result)
                grids.append(record)
                all_grids.append(record)
                if j==0:
                    energy=heat(q,grid)
            checks=[outlet_peaks(energy,flow,t,15.,m) for t,m in zip(states,MASS)]
            temps=np.array([c[0] for c in checks])
            a,k=np.unravel_index(temps.argmax(),temps.shape)
            errors=[]
            if not all(item["check_pass"] for item in grids):
                errors.append("local_AFD")
            if temps.max()>SALT_OUTLET_DESIGN_C:
                errors.append("outlet_temperature")
            if (energy[PATH_INDEX].sum(axis=1)>branch_caps(flow)).any():
                errors.append("branch_load")
            plans[eid]=on
            rows.append(dict(experiment=eid,scenario=sc.code,scene="moving",sec=row.seconds,
                assumption=desc,strategy=strategy,online=on.sum(),removed=(masks[i]&~on).sum(),
                added=(on&~masks[i]).sum(),mask_id=key(on),power_mw=energy.sum(),
                delta_vs_fixed_mw=energy.sum()-grids[0]["power_mw"] if strategy=="fixed" else
                energy.sum()-rows[-1]["power_mw"],relative_to_B00_mw=energy.sum()-row.dynamic_mw,
                flow_a=flow[0],flow_b=flow[1],peak_c=temps.max(),peak_at_s=checks[a][1][k],mass=MASS[a],
                peak_coarse=grids[0]["q"],peak_fine=grids[1]["q"],peak_audit=grids[2]["q"],
                fine_left=grids[1]["left"],audit_left=grids[2]["left"],feasible=not errors,
                reason="|".join(errors) or "pass",notice=NOTE))
        print(code,rows[-1].get("power_mw"),rows[-1]["reason"],flush=True)
    csv_out(OUT/"moving_perturbations.csv",rows)
    csv_out(AUDITS/"moving_grids.csv",all_grids)
    np.savez_compressed(AUDITS/"moving_mirrors.npz",kks=s.kks,pose=pose,vector=v,dni=dni,
                        salt=states,**plans)
    assert abs(rows[2]["peak_fine"]-rows[0]["peak_fine"]*1.01)<1.e-8


def local_sampling(s):
    df,masks=old_moments(s)
    i=df[df.scenario=="moving"].dynamic_fine_afd_ratio.idxmax()
    j=df.index[(df.scenario=="sudden")&(df.seconds==300)][0]
    sc=resolve("S3-P0")
    rec=s.model.rec
    with np.load(OUT/"static"/"B-S3-P3"/"static.npz") as data:
        p3=(s.beams(data["pose"]),data["on"])
    points=[]
    comparisons=[]
    for name,sc,beam,mask in [
            ("B00-static",sc,s.beams(),s.mask[0]),("M00",sc,old_beam(s,df,i)[0],masks[i]),
            ("B00-hold",sc,old_beam(s,df,j,j-1)[0],masks[j-1]),
            ("B-S3-P3",resolve("S3-P3"),*p3)]:
        b=masked(beam,mask)
        independent=independent_intercept(b,rec,steps=1536).sum()/1000
        for n,g in enumerate(s.grids):
            q=incident(b,g)
            limits=sc.grid(g,rec)
            stats=audit(q,limits,sc,g)
            integral=q.sum()*g.cell_area/1000
            comparisons.append(dict(experiment=name,scenario=sc.code,**stats,grid=str(GRIDS[n]),
                intercepted_mw=integral,independent_mw=independent,difference_kw=(integral-independent)*1000,
                relative_error=(integral-independent)/independent,power_mw=heat(q,g).sum(),notice=NOTE))
        az0,z0=stats["check_ratio_az_deg"],stats["check_ratio_z_m"]
        # 1/8 cell spacing within +/- one audit cell. Independent direct evaluation
        # includes two physical sides of every seam and the exact top/bottom.
        step_az=360/768/8
        step_z=rec.height/192/8
        for mode,az,z in (
            ("hotspot",az0+np.arange(-8,9)*step_az,z0+np.arange(-8,9)*step_z),
            ("seams",np.ravel(22.5*np.arange(16)[:,None]+[-1.e-7,1.e-7]),
                     np.linspace(rec.bottom,rec.top,385)),
            ("edges",(np.arange(1536)+.5)*360/1536,
                     np.r_[rec.bottom,rec.bottom+step_z,rec.top-step_z,rec.top])):
            aa,zz=np.meshgrid(az%360,z)
            azc,zc=aa.ravel(),zz.ravel()
            panel=panel_of(rec,azc)
            lim=sc.shape(panel,np.clip((zc-rec.bottom)/rec.height,0,1))
            xyz,normal=surface_point(rec,azc,zc),surface_normal(azc)
            obs=np.concatenate([footprints(b,xyz[k:k+64],normal[k:k+64]).sum(axis=0)
                                for k in range(0,len(lim),64)])
            data=metrics(obs,lim,sc)
            points.append(pd.DataFrame(dict(experiment=name,scenario=sc.code,mode=mode,
                           panel=NAMES[panel],az_deg=azc,z_m=zc,q=obs,L=lim,check=data["check"],
                           check_ratio=data["check_ratio"],left=data["left"],check_over=data["check_over"])))
        print(name,"网格与局部点复核完成",flush=True)
    csv_out(OUT/"optical_closure.csv",comparisons)
    samples=pd.concat(points,ignore_index=True)
    csv_out(AUDITS/"local_refinement.csv.gz",samples)
    csv_out(OUT/"local_peaks.csv",samples.loc[samples.groupby(["experiment","mode"]).check_ratio.idxmax()])


def repair_audit(s):
    folder=AUDITS/"repair"
    folder.mkdir(exist_ok=True,parents=True)
    sc=resolve("S3-P0")
    data,reason,idx,fixed,on,q0,limits=setup(s,Task("E1-B00"),sc,folder)
    assert not reason
    z,beams,F,p,cap,check,panel,bg=responses(s,idx,folder,(limits[0]*sc.work,limits[0]*sc.check),q0[0])
    group,ranks=s.model.group[idx]%6,s.model.ranks[idx]
    rows,plans=[],{}
    # Evaluate all 7×2 same-height solutions and alternative repair masks at all resolutions.
    # Fixed background is evaluated once. Changing only E1 is an exact additive update.
    for k in range(7):
        g,rounded=choose_groups(F[:,k],p[:,k],cap,group,ranks,panel)
        assigned=np.where(g.choice>=0,k,-1)
        h=reduce_problem(F,p,cap,[k],assigned)
        all_on=p[:,k]>0
        rem,fill,nrep,nswap=repair_by_loss(F[:,k],p[:,k],check,all_on,cap,s.grids[0].cell_area)
        # Keep a strictly comparable work-line V/P alternative as well.
        wr,wf,wn,ws=repair_by_loss(F[:,k],p[:,k],cap,all_on,cap,s.grids[0].cell_area)
        for label,mask in [("round",rounded),("G",g.choice>=0),("H1",h.choice>=0),
                 ("V_check",rem),("refill_check",fill),("V_work",wr),("refill_work",wf)]:
            code=f"repair-k{k}-{label}"
            plans[code]=mask
            for j,grid in enumerate(s.grids):
                q=q0[j]+incident(beams[k],grid,mask)
                state=salt_temperatures(heat(q,grid),RATED_FLOW)
                stats=audit(q,limits[j],sc,grid)
                rows.append(dict(experiment=code,method=label,k=k,z=z[k],grid=str(GRIDS[j]),
                        **stats,peak_a_c=state[0,-1],peak_b_c=state[1,-1],online=mask.sum(),
                        power_mw=heat(q,grid).sum(),check_swaps=nswap if label=="refill_check" else None,
                        work_swaps=ws if label=="refill_work" else None,notice=NOTE))
    csv_out(OUT/"repair_grids.csv",rows)
    np.savez_compressed(folder/"masks.npz",idx=idx,kks=s.kks[idx],**plans)
    table=pd.DataFrame(rows)
    valid=table.groupby("experiment").check_pass.all()
    output=table[table.grid==str(GRIDS[0])].copy()
    output["all_grids_pass"]=output.experiment.map(valid)
    csv_out(OUT/"repair_summary.csv",output)
    print("E1 repair",len(rows),flush=True)


def thermal_balance(s):
    """Integrate enthalpy transport independently for the executed ZOH inputs."""
    loads=[]
    for level,power,m in [(80,285,719.4),(100,356,853.6)]:
        loads.append(dict(experiment="T-rated",percent=level,reported_load_mw=power,
                     reported_flow_kg_s=m,enthalpy_kj_kg=power*1000/m,implied_cp_kj_kg_k=power*1000/m/275,
                     rated_cp_kj_kg_k=CP,predicted_mw=275*CP*m/1000,
                     source="哈密工程说明负荷表，原始口径待核对"))
    csv_out(OUT/"rated_heat.csv",loads)
    steady=[]
    for eid in ("B-S3-P0","B-S1-P3","B-S3-P3","B-S5-P3","F-combined"):
        with np.load(OUT/"static"/eid/"static.npz") as src:
            flows=src["flows"]
            p=heat(src["q0"],s.grids[0])
            salt=src["outlets"]
        for j,route in enumerate(SERIES_PATHS.values()):
            prev=SALT_INLET_C
            for k,panel in enumerate(route):
                hout=salt[j,k]
                mw=p[PATH_INDEX[j,k]]
                carried=(hout-prev)*flows[j]*CP/1000
                steady.append(dict(experiment=eid,route="AB"[j],order=k+1,panel=panel,Tin=prev,Tout=hout,
                              flow_kg_s=flows[j],total=flows.sum(),dh_kj_kg=CP*(hout-prev),
                              intercepted_mw=mw/.95,absorbed_mw=mw,net_salt_model_mw=carried,
                              loss_assumed_kw=0.,storage_kw=0.,residual_kw=(mw-carried)*1000,notice=NOTE))
                prev=hout
    csv_out(OUT/"static_heat_balance.csv",steady)
    traces,balances=[],[]
    for eid in ("E-S3-P0-D3","E-S3-P0-D4","E-S3-P0-batches","E-S1-P3-D0","EF-combined-D4"):
        root=EVENT/eid.rsplit("-",1)[0]/eid
        timeline=pd.read_csv(root/"timeline.csv",converters={"flow_a":float,"flow_b":float})
        flows=timeline[["flow_a","flow_b"]].to_numpy()
        with np.load(root/"trajectory.npz") as raw:
            t=raw["t"]
            T=raw["salt"]
            P=raw["heat"][:,PATH_INDEX]
        independent=T[0].copy()
        series=[independent.copy()]
        cumulative=np.zeros_like(independent)
        worst=np.zeros_like(independent)
        for i,dt in enumerate(np.diff(t)):
            if dt==0:
                if not np.array_equal(T[i],T[i+1]):
                    raise ArithmeticError("光斑阶跃不应造成盐温瞬时跃变")
                series.append(independent.copy())
                continue
            flow=(flows[i]+flows[i+1])[None,:,None]/2
            p_kw=(P[i]+P[i+1])*500
            def rate(t0,y):
                temps=y[:80].reshape(5,2,8)
                inlet=np.empty_like(temps)
                inlet[:,:,1:]=temps[:,:,:-1]
                inlet[:,:,0]=SALT_INLET_C
                flux=flow*CP*(temps-inlet)
                return np.r_[((p_kw-flux)/MASS[:,None,None]/CP).ravel(),flux.ravel()]
            ode=solve_ivp(rate,(0,dt),np.r_[independent.ravel(),np.zeros(80)],method="DOP853",
                         rtol=1.e-11,atol=1.e-11)
            if not ode.success:
                raise ArithmeticError(ode.message)
            independent=ode.y[:80,-1].reshape(5,2,8)
            series.append(independent.copy())
            dh=ode.y[80:,-1].reshape(5,2,8)
            storage=MASS[:,None,None]*CP*(T[i+1]-T[i])
            diff=abs(p_kw*dt-dh-storage)
            worst=np.maximum(worst,diff)
            cumulative+=dh
        series=np.asarray(series)
        for u,m in enumerate(MASS):
            for j,branch in enumerate(SERIES_PATHS.values()):
                for k,panel in enumerate(branch):
                    analytical=T[:,u,j,k]
                    numeric=series[:,u,j,k]
                    joules=np.dot(np.diff(t),(P[1:,j,k]+P[:-1,j,k])*500)
                    accumulated=m*CP*(analytical[-1]-analytical[0])
                    residual=joules-cumulative[u,j,k]-accumulated
                    balances.append(dict(experiment=eid,kg_per_panel=m,branch="AB"[j],panel=panel,
                        order=k+1,absorbed_kj=joules,transport_kj=cumulative[u,j,k],loss_assumed_kj=0.,
                        inventory_change_kj=accumulated,residual_kj=residual,
                        worst_interval_kj=worst[u,j,k],max_numerical_c=abs(numeric-analytical).max(),
                        peak_change_c=numeric.max()-analytical.max(),peak_shift_s=t[numeric.argmax()]-t[analytical.argmax()],
                        notice=NOTE))
                    if panel in ("E1","W1","W8","E8"):
                        traces.append(pd.DataFrame(dict(experiment=eid,time_s=t,mass_kg=m,panel=panel,
                          analytic_c=analytical,dop853_c=numeric,
                          q_mw=P[:,j,k],flow_kg_s=flows[:,j],tau_s=m/flows[:,j])))
    csv_out(OUT/"event_heat_balance.csv",balances)
    csv_out(AUDITS/"thermal_trace.csv.gz",pd.concat(traces,ignore_index=True))
    print("DOP853 residual",pd.DataFrame(balances).max_numerical_c.max(),flush=True)


def profile_audit(s):
    rows=[]
    for j in range(5):
        sc=resolve(f"S3-P{j}")
        integral=physical_factor(f"P{j}",.1,[(0,1,1)])*sc.level
        for u in (0.,.25,.5,.75,1.):
            y=sc.query("E1",u)
            rows.append(dict(experiment=f"T-AFD-P{j}",scenario=sc.code,scenario_id=sc.id,panel="E1",u=u,
                             z=s.model.rec.bottom+u*s.model.rec.height,physical_mean=integral,
                             incident=float(y["limit"]),work=float(y["work"]),check=float(y["check"]),
                             notice=NOTE))
    csv_out(OUT/"profile_five_points.csv",rows)
    comparisons=[]
    for i in range(1,6):
        for j in range(5):
            sc=resolve(f"S{i}-P{j}")
            for grid in s.grids:
                L=sc.grid(grid,s.model.rec)
                comparison=dict(experiment=f"B-{sc.code}",scenario=sc.code,scenario_id=sc.id,
                             grid=str(grid.shape[::-1]),declared=sc.level,grid_avg=L.mean(),
                             sampling_error=L.mean()-sc.level,min_kw=L.min(),max_kw=L.max(),
                             limits_id=key(L),notice=NOTE)
                with np.load(OUT/"static"/("B-"+sc.code)/"static.npz") as raw:
                    assert np.array_equal(raw["l"+str(GRIDS.index(grid.shape[::-1]))],L)
                comparisons.append(comparison)
    csv_out(OUT/"limits_verified.csv",comparisons)


def evidence(s):
    flat=[
        ("候选镜与KKS","14564 行剔除移走4面和待定60面","坐标表与DWG","实机前必需","14,366 面与候选相差134面，需带日期KKS清册","投入上限和行动范围"),
        ("塔心","416501.5000 / 4831770.0001 m","00环79点拟合","可估算","测量控制点和图版","镜位至塔矢量"),
        ("高程与转心","端板代理713.9787 m，端板至转心+4.62 m","坐标表及暂定","可估算","端板定义与塔基地坪高程","光斑中心与距离"),
        ("方位","北0°顺时针，格北近似差−0.712612495°","坐标表及投影近似","实机前必需","投影转换参数与屏缝测量","E1归属与光斑位置"),
        ("接收器筒体","中心200 m，直径14.15 m，受热高15.69 m","项目说明","可估算","16屏首屏方位及缝宽、边缘禁区","屏面几何与禁照"),
        ("盐路","A与B各8屏串联，具体顺序见 circuits.csv","任务指定","实机前必需","签发的流程图、阀位、屏内流向及旁路","两路温峰与耦合"),
        ("管材","N06625，外径42.2 mm，壁厚1.65 mm","哈密工程说明","实机前必需","材质批次、涂层、管数、节距、绕流及偏流","逐管热应力与温度"),
        ("AFD","1,000 kW/m²参照及五档五型，m=.05，δ=.012","研究假设","实机前必需","核准的入射口径限值和适用域、主导约束与组合载荷","不得作安全结论"),
        ("热状态修正","屏均盐温和分路流量，a=b=0.10","研究敏感性","可估算","单管温流场及限制来源","影响高温端承载"),
        ("熔盐","290→565 ℃，定比热按额定焓升，忽略散热","工程负荷表及假设","实机前必需","盐物性、热损、库存、金属热容、测点和时滞","净入盐与储能"),
        ("负荷","285 MW / 719.4 kg/s 与356 MW / 853.6 kg/s","工程负荷表","实机前必需","确认热负荷口径及80%行","比热与支路预算"),
        ("光学","48.5 m²等效，ρ=.93，洁净度.97，α=.95，太阳2.51 mrad，斜率1.6 mrad","工程面积及假设","可估算","分面焦距、实测光斑、反射与吸收、遮挡","峰值和截获损失"),
        ("瞄准","中心射线理想命中，M04单列扰动","任务指定","可估算","实际跟踪和聚焦误差","局部热点"),
        ("云影","E2合成云场，事件期间晴空DNI与太阳方向冻结，15秒采样","研究假设","可估算","可对时的云图及DNI","提前量与相位"),
        ("执行","数据0.1秒、通信0.1秒、回执0.15秒，分批离散切换","研究假设","实机前必需","速率、扫掠轨迹、吞吐、拒动、联锁与回执统计","生效延迟与中途风险"),
        ("泵阀","0.8 kg/s²，负荷请求余2.5%，每路25%至100%","原型假设","实机前必需","实测启停、流量范围、压降与泵效、最低可用温度","温峰、低温和泵耗"),
        ("测点","出口按A路W8、B路E8模型值取峰","研究假设","实机前必需","测温位置、频率、精度和时钟对齐","无法作现场误差统计")]
    csv_out(OUT/"assumptions.csv",pd.DataFrame(flat,columns=["项目","当前数值或处理","依据","性质","待补数据","影响"]))
    rows=[]
    for path,seq in SERIES_PATHS.items():
        for i,p in enumerate(seq):
            rows.append(dict(path=path,order=i+1,panel=p,direction="unknown",inlet_from=seq[i-1] if i else "cold_header",
                        outlet_to=seq[i+1] if i<7 else "hot_header",mass_per_screen_kg="|".join(map(str,MASS)),
                        tube_count=None,pitch_mm=None,coating=None,material="N06625",od_mm=42.2,wall_mm=1.65,
                        source="任务指定屏间串联，屏内方向待核对"))
    csv_out(OUT/"circuits.csv",rows)
    rows=[]
    for p in ("E1","W1","W8"):
        for code,desc,needs in [
                ("stress","热应力","温度梯度、压力、循环寿命、约束支承和材料许用应力"),
                ("corrosion","腐蚀","腐蚀裕量、盐成分、时间与壁温关系"),
                ("wall","管壁温度","管周受热、导热、涂层与壁温限制"),
                ("film","盐膜温度","流量偏差、盐物性、传热系数与盐膜温度界限")]:
            rows.append(dict(panel=p,source="unavailable",constraint=code,description=desc,
                             missing=needs,limit_kw_m2=None,valid=False,applied=False,notice=NOTE))
    csv_out(OUT/"physical_limits_pending.csv",rows)


def worker(name):
    with threadpool_limits(limits=1):
        return globals()[name](snapshot())


def run_audits():
    s=snapshot()
    AUDITS.mkdir(exist_ok=True,parents=True)
    evidence(s)
    profile_audit(s)
    with ProcessPoolExecutor(max_workers=5) as pool:
        results=list(pool.map(worker,["capacity_audit","moving_sensitivity","local_sampling",
                                     "thermal_balance","repair_audit"]))
    scope_suite(results[0])
    from .additional import executed_capacity
    executed_capacity()
