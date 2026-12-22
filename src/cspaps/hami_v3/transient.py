"""Hami V3 event clock and five-inventory thermal state. All trial states are copies."""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math
import time

import numpy as np
from numba import njit

from cspaps.hami import (PATH_INDEX, SALT_CP_J_KG_K, SALT_INLET_C, SALT_OUTLET_DESIGN_C,
                         RATED_FLOW, transient_budget, branch_caps, Beams)
from .afd import ALL
from .common import MASS, NAMES, means, key, heat, incident, subset
from .event_library import OFFSETS, WINDOW, mixed, panel_max


@dataclass(frozen=True)
class Trial:
    strategy: str="D3"
    phase: float=-.001  # elapsed from previous sample. Negative = before next sample
    ramp: float=0.
    delay: float=1.
    reserve: float=0.
    dt: float=.5
    pump: float=.8
    lead: float=0.
    ideal: bool=False
    high_pump: bool=False
    sensor: float=.1
    comm: float=.1
    ack: float=.15
    batch_size: int=0
    spacing: float=.5
    refuse: float=0.
    lost_ack: bool=False
    timeout: bool=False
    budget: float=15.
    seed: int=20261218
    clear_start: bool=False

    def __post_init__(self):
        if self.strategy not in ("D0","D1","D2","D3","D4"):
            raise ValueError("未知动态策略")
        for k,v in asdict(self).items():
            if k!="strategy" and (not np.isfinite(v) or (k!="phase" and v<0)):
                raise ValueError("无效动态参数 "+k)
        if (not -15<self.phase<15 or not .01<=self.dt<=2 or self.delay>60 or
                self.ramp>180 or self.reserve>1 or self.refuse>1 or self.pump<=0 or
                self.batch_size!=int(self.batch_size) or self.budget<=0):
            raise ValueError("动态步长、相位、云散、预留、流量或吞吐越界")
        if self.reserve and self.strategy!="D4":
            raise ValueError("额外预留仅适用 D4")

    def recovery(self,t):
        if self.clear_start:
            return 1.
        if t<0:
            return 0.
        return min(1.,t/self.ramp) if self.ramp else 1.

    def samples(self,stop=WINDOW[1]):
        offset=0. if self.ideal else -self.phase
        return [15.*n+offset for n in range(-5,math.ceil(stop/15.)+2) if WINDOW[0]<=15.*n+offset<stop]


@njit(cache=True)
def advance(temp,flow,requested,ramp,inventory,old_q,new_q,path,steps,duration):
    """Exponential ZOH on subinterval midpoint inputs. Returns the history including the left endpoint."""
    ns=len(inventory)
    state=np.empty((steps+1,ns,2,8))
    m=np.empty((steps+1,2))
    state[0]=temp
    m[0]=flow
    eq=np.empty(8)
    coeff=np.empty(8)
    dt=duration/steps
    for j in range(steps):
        weight=(j+.5)/steps
        for k in range(2):
            m[j+1,k]=m[j,k]+max(-ramp*dt,min(ramp*dt,requested[k]-m[j,k]))
            # Use the exact pump rate at the midpoint. The event clock splits
            # segments where a pump reaches the requested rate.
            rate=.5*(m[j,k]+m[j+1,k])
            tin=SALT_INLET_C
            for p in range(8):
                i=path[k,p]
                tin+=1.e6*(old_q[i]+weight*(new_q[i]-old_q[i]))/SALT_CP_J_KG_K/rate
                eq[p]=tin
            for a in range(ns):
                x=rate*dt/inventory[a]
                coeff[0]=math.exp(-x)
                for p in range(1,8):
                    coeff[p]=coeff[p-1]*x/p
                for p in range(8):
                    val=eq[p]
                    for u in range(p+1):
                        val+=coeff[u]*(state[j,a,k,p-u]-eq[p-u])
                    state[j+1,a,k,p]=val
    return state,m


def simulate_hold(t,flow,power):
    return advance(t,flow,flow,0.,MASS,power,power,PATH_INDEX,1,15.)[0][-1]


@dataclass
class Field:
    number: int
    on: np.ndarray
    pose_ids: np.ndarray
    flux: list
    thermal: np.ndarray
    identity: str
    mask_id: str
    pose_id: int
    support: list|None=None


def catalogue(lib,index):
    cache=lib.cache.setdefault("complete",{})
    index=int(index)
    if index not in cache:
        pid=index//lib.nm
        ids=np.where(lib.s.sector==lib.target,pid,0).astype(np.int8)
        mask=lib.mask(index)
        cache[index]=Field(index,mask,ids,[q[index] for q in lib.all_q],lib.thermal[index],
                           key(mask,ids),key(mask),pid)
    return cache[index]


def actual_beams(lib,on,ids,recovery):
    """Build the actual per-KKS beam list, including batches in different endpoint poses."""
    cache=lib.cache.setdefault("beams",{})
    if not cache:
        for i,pose in enumerate(lib.poses):
            cache[i]=lib.s.beams(pose)
    fields=("aim","t","sigma","power")
    arrays=[getattr(cache[0],k).copy() for k in fields]
    for i in np.unique(ids):
        if not i:
            continue
        where=(ids==i)
        for a,k in zip(arrays,fields):
            a[where]=getattr(cache[int(i)],k)[where]
    arrays[-1]*=on*(lib.tau+(1.-lib.tau)*recovery)
    return Beams(*arrays)


def partial(lib,old,target,idx,number):
    """Commit an actual subset. An unacknowledged command has no special optical effect."""
    on,ids=old.on.copy(),old.pose_ids.copy()
    on[idx]=target.on[idx]
    ids[idx]=target.pose_ids[idx]
    if np.array_equal(on,target.on) and not np.any(on & (ids!=target.pose_ids)):
        return target
    if not len(idx):
        return old
    # Sum the actual beams again so no negative residual can survive cancellation.
    b=actual_beams(lib,on,ids,1.)
    lower=Beams(b.aim,b.t,b.sigma,b.power*lib.tau)
    pairs=[np.stack((incident(lower,g),incident(b,g))) for g in lib.s.grids]
    thermal=np.stack([heat(q,lib.s.grids[0]) for q in pairs[0]])
    return Field(number,on,ids,pairs,thermal,key(on,ids),key(on),-1)


def correction(lib,temp,flow):
    # A shared action must work for all five inventories. Every inventory
    # uses its own temperatures. A common optical test uses the strictest
    # *per-panel* multiplier. No temperature is averaged across inventories.
    factors,valid=lib.sc.correction_array(means(temp),flow)
    if not valid.all():
        raise ValueError("state_out_of_domain")
    return factors.min(axis=0)


def trial_filters(lib,current,trial,level,temps,flows):
    """Only present observations, current physical state and the clear envelope enter the search."""
    x=level+(1-level)*trial.reserve
    choices=lib.actions
    valid=np.ones(len(choices),bool)
    if trial.strategy=="D1":
        valid &= lib.pose_idx==0
    if trial.strategy=="D2":
        valid &= lib.mask_idx==0
    prev=np.unique(current.pose_ids[(lib.s.sector==lib.target)&current.on])
    if not len(prev):
        prev=[0]
    for pid in prev:
        valid &= np.max(np.abs(OFFSETS[lib.pose_idx]-OFFSETS[pid]),axis=1)<=.5
    curr=correction(lib,temps,flows)
    # Optical decision uses actual per-cell limits. A linear combination
    # of endpoint *peaks* would generally overestimate the moving maximum.
    if x==0 or x==1:
        peaks=lib.peaks[0][:,int(x)]
    else:
        token=("peak",float(x))
        if token not in lib.cache:
            mixed_q=mixed(lib.all_q[0][:,0],lib.all_q[0][:,1],x)
            norm=np.divide(mixed_q,lib.shape[0],where=lib.shape[0]>0,
                           out=np.where(mixed_q>0,np.inf,0.))
            lib.cache[token]=panel_max(norm,lib.s.grids[0])
        peaks=lib.cache[token]
    # Strict check is done again on *all three* grids before a command.
    valid &= np.all(peaks<=lib.sc.work*curr,axis=1)
    p=mixed(lib.thermal[:,0],lib.thermal[:,1],x)
    power=mixed(lib.thermal[:,0],lib.thermal[:,1],level).sum(axis=1)
    # Full flow capacity for the applied branch flow and all sampled transient limits.
    valid &= np.all(p[:,PATH_INDEX].sum(axis=2)<=branch_caps(flows),axis=1)
    for i,mass in enumerate(MASS):
        if not valid.any():
            break
        budget=transient_budget(flows,temps[i],15.,mass)
        valid &= (np.einsum("tjk,ajk->atj",budget,p[:,PATH_INDEX]).max(axis=(1,2))<=1)
    return choices[valid][np.argsort(-power[valid],kind="stable")],p,curr,x


def dispatch(lib,current,trial,level,temps,flows):
    """Maximise current absorbed MW over catalogue options. No movement or uniformity cost."""
    begin=time.perf_counter()
    trace=[]
    result=dict(solve_s=0.,verify_s=0.,available=0,examined=0,status="hold",trace=trace)
    if trial.strategy=="D0":
        return None,result
    if trial.timeout and level>0:
        return None,dict(result,status="timeout_injected",solve_s=trial.budget)
    try:
        order,p,curr,x=trial_filters(lib,current,trial,level,temps,flows)
    except (RuntimeError,ValueError) as exc:
        return None,dict(result,status=str(exc),solve_s=time.perf_counter()-begin)
    t1=time.perf_counter()
    result.update(solve_s=t1-begin,available=len(order))
    selected=None
    for a in order:
        result["examined"]+=1
        # At fixed integer action, the heat step has no dependence on the
        # limit. One prediction and re-evaluation gives the exact fixed
        # action update, always from a fresh copy of the same state.
        predicted=simulate_hold(temps,flows,p[a])
        try:
            final=correction(lib,predicted,flows)
        except ValueError:
            trace.append(dict(action=int(a),stop="state_out_of_domain"))
            continue
        bound=np.minimum(curr,final)
        excess=-np.inf
        max_d=0.
        for j,g in enumerate(lib.s.grids):
            q=mixed(*lib.all_q[j][a],x)
            c=lib.shape[j]*bound[g.panel]
            limit=c*(lib.sc.work if j==0 else lib.sc.check)
            delta=q-limit
            cell=int(delta.argmax())
            if delta[cell]>excess:
                excess=float(delta[cell])
                hotspot=dict(panel=ALL[g.panel[cell]],cell=cell,grid="×".join(map(str,g.shape[::-1])) )
            max_d=max(max_d,np.max(lib.shape[j]*np.abs(final-curr)[g.panel]))
        ok=excess<=0 and np.all(predicted[:,:,-1]<=SALT_OUTLET_DESIGN_C)
        trace.append(dict(action=int(a),max_change_c=float(np.max(np.abs(predicted-temps))),
                          max_change_kw=max_d,excess_kw=excess,**hotspot,iteration=1,
                          stop="integer_rechecked" if ok else "skip_candidate"))
        if ok:
            selected=int(a)
            break
        if time.perf_counter()-begin>trial.budget:
            break
    result["verify_s"]=time.perf_counter()-t1
    if result["solve_s"]+result["verify_s"]>trial.budget:
        return None,dict(result,status="timeout")
    result["status"]="selected" if selected is not None else "no_catalogue_solution"
    return selected,result


@dataclass
class Segment:
    times: np.ndarray
    x: np.ndarray
    salt: np.ndarray
    flow: np.ndarray
    optical: Field
    requested: np.ndarray
    reason: str


class EventClock:
    """Sample → arrive → compute → deliver → turn → new optical state.

    Event endpoints are bracketing values, so a discontinuity never creates
    a fictitious trapezoid. No changes to an executing batch are permitted.
    """
    def __init__(self,lib,trial,eid,detail=False,latencies=None):
        self.lib,self.trial,self.eid=lib,trial,eid
        self.detail=detail
        self.latencies=latencies
        self.decisions,self.movements,self.records,self.iterations=[],[],[],[]
        self.segments=[]
        self.frames={}
        self.by_sector=np.zeros((16,3),int)
        self.movecount=np.zeros(lib.s.n,int)
        self.distance=np.zeros(lib.s.n)
        self.rng=np.random.default_rng(trial.seed)
        self.active=catalogue(lib,0)
        self.time=WINDOW[0]
        self.stop_s=WINDOW[1]
        self.flow=lib.initial_flow.copy()
        self.requested=self.flow.copy()
        self.temp=np.broadcast_to(lib.initial_temp,(len(MASS),2,8)).copy()
        if trial.clear_start:
            self.active=catalogue(lib,int(np.flatnonzero(np.all(lib.masks==lib.static_mask,axis=1))[0]))
            self.flow=self.requested=lib.static_flow.copy()
            self.temp=np.broadcast_to(lib.static_temp,(len(MASS),2,8)).copy()
        self.frames[self.active.number]=self.active
        self.next_id=-1
        self.queue=[]
        self.seq=0
        self.pending=0
        self.reason="initial"
        self.first_pump=None
        self.ack_missing=False
        self.refused=False
        self.forecast=trial.lead>0

    def schedule(self,t,kind,payload=None):
        from heapq import heappush
        self.seq+=1
        # At a coincident sample an arrived batch is already physically in place.
        priority={"switch":0,"pump":1,"cloud":2,"sample":3,"decision":4,"end":5}[kind]
        heappush(self.queue,(t,priority,self.seq,kind,payload))

    def integrate(self,until):
        lib,tr=self.lib,self.trial
        while until-self.time>1.e-10:
            times=np.abs(self.flow-self.requested)/tr.pump
            next_break=min([until]+[self.time+r for r in times if r>1.e-9])
            duration=next_break-self.time
            if duration<1.e-10:
                break
            n=max(1,int(np.ceil(duration/tr.dt-1.e-12)))
            x0=tr.recovery(self.time)
            x1=tr.recovery(next_break)
            if next_break==0. and self.time<0 and not tr.clear_start:
                x1=0.
            q0=mixed(*self.active.thermal,x0)
            q1=mixed(*self.active.thermal,x1)
            salt,pump=advance(self.temp,self.flow,self.requested,tr.pump,MASS,q0,q1,PATH_INDEX,n,duration)
            self.segments.append(Segment(np.linspace(self.time,next_break,n+1),np.linspace(x0,x1,n+1),
                                         salt,pump,self.active,self.requested.copy(),self.reason))
            self.temp=salt[-1]
            self.flow=pump[-1]
            self.time=next_break
            self.reason="pump_limit"
        self.time=until

    def decide(self,observed):
        lib,tr=self.lib,self.trial
        sample,x,lookahead=observed
        t=self.time
        level=lookahead if self.forecast else x
        requested=lib.clear_flow if tr.high_pump else lib.query_flow(level)
        if not tr.clear_start:
            self.schedule(t+(0 if tr.ideal else tr.comm),"pump",requested)
        row=dict(experiment=self.eid,cycle=len(self.decisions),sample_s=sample,
                 arrived_s=t,observed=x,decision_input=level,observed_plan=self.active.identity,
                 forecast=self.forecast,solve_start_s=t,flow_a=self.flow[0],flow_b=self.flow[1],
                 requested_a=requested[0],requested_b=requested[1])
        self.decisions.append(row)
        if self.pending:
            row.update(status="busy_hold",solve_s=0.,verify_s=0.)
            return
        action,stats=dispatch(lib,self.active,tr,level,self.temp.copy(),self.flow.copy())
        self.iterations.extend(dict(experiment=self.eid,cycle=row["cycle"],**r) for r in stats.pop("trace"))
        row.update(stats)
        a,b=stats["solve_s"],stats["verify_s"]
        if self.latencies is not None and row["cycle"] in self.latencies:
            a,b=self.latencies[row["cycle"]]
        if tr.ideal:
            a=b=0.
        # Playback costs are diagnostic. Recorded times alone drive the simulated clock.
        if self.latencies is not None and row["cycle"] in self.latencies or tr.ideal:
            row.update(cpu_solve_s=stats["solve_s"],cpu_verify_s=stats["verify_s"],solve_s=a,verify_s=b)
        row["solve_end_s"]=t+a
        row["verify_end_s"]=t+a+b
        if action is None:
            return
        target=catalogue(lib,action)
        before=self.active
        ids=(before.on!=target.on)|(before.on&target.on&(before.pose_ids!=target.pose_ids))
        count=int(ids.sum())
        row.update(action=action,commanded_plan=target.identity,actions=count)
        if not count:
            row.update(status="unchanged_optimum")
            return
        if np.any((before.on!=target.on)&~lib.allowed) or np.any(
                (before.pose_ids!=target.pose_ids)&(lib.s.sector!=lib.target)):
            raise AssertionError("dispatch permission violated")
        sent=t+a+b
        delivered=sent+(0 if tr.ideal else tr.comm)
        row.update(sent_s=sent,delivered_s=delivered)
        changed=np.flatnonzero(ids)
        # Deterministic KKS order, including turns. No perfect ordering by future hazard.
        changed=changed[np.argsort(lib.s.kks[changed],kind="stable")]
        size=int(tr.batch_size or count)
        for j,k in enumerate(range(0,count,size)):
            idx=changed[k:k+size]
            start=delivered+j*tr.spacing
            effective=start+(0 if tr.ideal else tr.delay)
            self.schedule(effective,"switch",(idx,target,row,j,start))
            self.pending+=1

    def switch(self,payload):
        idx,target,cmd,j,started=payload
        tr,lib=self.trial,self.lib
        t=self.time
        before=self.active
        self.pending-=1
        # Inject faults in the first affected command, then allow a retry with fresh telemetry.
        dropped=tr.lost_ack and not self.ack_missing and cmd["decision_input"]>0
        fail=np.zeros(len(idx),bool)
        if tr.refuse and not self.refused and cmd["decision_input"]>0:
            fail[self.rng.choice(len(idx),max(1,int(round(len(idx)*tr.refuse))),replace=False)]=True
        self.ack_missing|=dropped
        self.refused|=bool(fail.any())
        actual=idx[~fail]
        self.active=partial(lib,before,target,actual,self.next_id)
        self.frames[self.active.number]=self.active
        if self.active.number==self.next_id:
            self.next_id-=1
        after=self.active
        added=~before.on[idx]&after.on[idx]
        removed=before.on[idx]&~after.on[idx]
        moved=before.on[idx]&after.on[idx]&(before.pose_ids[idx]!=after.pose_ids[idx])
        old=lib.poses[before.pose_ids[idx],lib.s.sector[idx]]
        new=lib.poses[after.pose_ids[idx],lib.s.sector[idx]]
        asked=lib.poses[target.pose_ids[idx],lib.s.sector[idx]]
        self.movecount[actual]+=1
        self.distance[idx]+=np.where(moved,np.hypot(lib.s.model.rec.radius*np.radians(old[:,0]-new[:,0]),
                                                   new[:,1]-old[:,1]),0.)
        for u,change in enumerate([added,removed,moved]):
            self.by_sector[:,u]+=np.bincount(lib.s.sector[idx[change]],minlength=16)
        row=dict(experiment=self.eid,cycle=cmd["cycle"],batch=j,sent_s=cmd["sent_s"],
                 delivered_s=cmd["delivered_s"],turn_start_s=started,
                 leave_s=t if len(actual) else None,arrival_s=t if len(actual) else None,
                 ack_s=None if dropped else t+tr.ack,missing_ack=dropped,refused=int(fail.sum()),
                 before=before.identity,after=after.identity,commanded=target.identity,
                 action=target.number,executed=len(actual),added=int(added.sum()),
                 removed=int(removed.sum()),moved=int(moved.sum()),after_cloud=cmd["sample_s"]>=0)
        self.movements.append(row)
        self.reason="batch_effective"
        if self.detail:
            import pandas as pd
            sky=lib.tau[idx]+(1-lib.tau[idx])*tr.recovery(t)
            frame=dict(**row,id=lib.s.model.field.ids[idx],kks=lib.s.kks[idx],
                       sector=NAMES[lib.s.sector[idx]],old_on=before.on[idx],command_on=target.on[idx],
                       actual_on=after.on[idx],old_az=old[:,0],old_z=old[:,1],command_az=asked[:,0],
                       command_z=asked[:,1],actual_az=new[:,0],actual_z=new[:,1],
                       status=np.where(fail,"refused","effective"),dni=lib.s.dni*sky)
            frame["leave_s"]=frame["arrival_s"]=np.where(fail,np.nan,t)
            self.records.append(pd.DataFrame(frame))

    def run(self):
        tr=self.trial
        for t in tr.samples():
            self.schedule(t,"sample")
        self.schedule(0.,"cloud")
        if tr.ramp:
            self.schedule(tr.ramp,"cloud")
        self.schedule(WINDOW[1],"end")
        if tr.high_pump:
            self.schedule(WINDOW[0],"pump",self.lib.clear_flow)
        return self.process()

    def extend(self,stop):
        """Continue from the actual last state and in-flight queue, retaining the original boundary."""
        if self.time!=self.stop_s or stop<=self.stop_s:
            raise ValueError("延长窗口起点不正确")
        for t in self.trial.samples(stop):
            if t>=self.stop_s:
                self.schedule(t,"sample")
        self.stop_s=stop
        self.schedule(stop,"end")
        return self.process()

    def process(self):
        from heapq import heappop
        tr=self.trial
        while self.queue:
            t,_,_,kind,payload=heappop(self.queue)
            self.integrate(t)
            if kind=="end":
                break
            self.reason=kind
            if kind=="sample":
                self.schedule(t+(0 if tr.ideal else tr.sensor),"decision",
                              (t,tr.recovery(t),tr.recovery(t+tr.lead)))
            elif kind=="decision":
                self.decide(payload)
            elif kind=="pump":
                if not np.array_equal(payload,self.requested) and self.first_pump is None:
                    self.first_pump=t
                self.requested=payload
            elif kind=="switch":
                self.switch(payload)
        return self
