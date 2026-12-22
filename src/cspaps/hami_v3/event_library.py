"""Precompute optical responses only. Event controllers receive observations, never future cloud times."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
import numpy as np
import pandas as pd

from cspaps.hami import (RATED_FLOW, PATH_INDEX, beams_at, branch_caps, salt_temperatures,
                         Beams, SALT_CP_J_KG_K, SALT_INLET_C, SALT_OUTLET_DESIGN_C)
from cspaps.hami_study import replay_cloud
from cspaps.clouds import CloudField

from .common import (NAMES, NOTE, GRIDS, heat, masked, subset, incident, means, key, MASS,
                     location, csv_out, write_json)
from .afd import ALL, audit
from .static import group_pick, field_maps, sector_maps

# Relative to the static target. One sector only. Mirror on/off sets can span a broader area.
OFFSETS = np.array([[0.,0.],[.5,-.5],[-.5,.5],[0.,-.5],[0.,.5]])
WINDOW=(-60.,240.)


def nearest(panel):
    return ((panel-1)%16,panel,(panel+1)%16)


def members(target,permission):
    if permission=="all":
        return tuple(range(16))
    if permission=="near":
        return nearest(target)
    if permission=="local":
        return (target,)
    if isinstance(permission,tuple) and permission and all(p in range(16) for p in permission):
        return permission
    raise ValueError("未知投撤镜权限")


def panel_max(q,grid):
    """Consecutive panel cells. Input ends in the flattened physical grid."""
    az=grid.shape[1]//16
    return np.asarray(q).reshape(*q.shape[:-1],grid.shape[0],16,az).max(axis=(-3,-1))


def beam_slice(b,idx,power):
    c=subset(b,idx)
    return Beams(c.aim,c.t,c.sigma,c.power*power[idx])


def response_cube(beams,ids,masks,sky,g):
    """Each identical membership pattern is accumulated once. No limit enters this optical cache."""
    if not len(ids):
        return np.zeros((len(masks),len(g.panel)))
    take=masks[:,ids].T
    active=take.any(axis=1)&(sky[ids]>0)
    if not active.any():
        return np.zeros((len(masks),len(g.panel)))
    ids=ids[active]
    patterns,groups=np.unique(take[active],axis=0,return_inverse=True)
    b=beam_slice(beams,ids,sky)
    split=b.grouped(g,groups.reshape(-1).astype(np.int64),len(patterns))/1000.
    return (patterns.T.astype(float)@split)


def build_optical(s,poses,mask_table,tau,target,g):
    control=s.sector==target
    bg,sub=np.flatnonzero(~control),np.flatnonzero(control)
    clear=np.ones(s.n)
    all_b=[s.beams(p) for p in poses]
    cubes=[]
    for sky in (tau,clear):
        background=response_cube(all_b[0],bg,mask_table,sky,g)
        data=np.stack([background+response_cube(b,sub,mask_table,sky,g) for b in all_b])
        cubes.append(data.reshape(-1,len(g.panel)))
    return np.stack(cubes,axis=1)


def mixed(a,b,x):
    if x==0:
        return a
    if x==1:
        return b
    return a+(b-a)*x


def load_flow(power,headroom=1.025):
    return np.clip(np.asarray(power)[...,PATH_INDEX].sum(axis=-1)*headroom*RATED_FLOW/
                   branch_caps(RATED_FLOW),.25*RATED_FLOW,RATED_FLOW)


class Library:
    """A single, deterministic library of admissible points and integer KKS masks.

    Catalogue construction uses a synthetic shading envelope and its clear
    counterpart. It does not use the time of a cloud change or later observations.
    """
    def __init__(self,s,sc,static_folder,panel="E2",permission="all", *,fixed=False,cloud_panel=None,frozen=None):
        start=time.perf_counter()
        self.s,self.sc=s,sc
        self.target=ALL.index(panel)
        self.permission=permission
        permitted=members(self.target,permission)
        self.allowed=np.isin(s.sector,permitted)&s.available
        self.record=Path(static_folder)
        with np.load(self.record/"static.npz") as raw:
            self.pose=raw["pose"].copy()
            self.static_mask=raw["on"].copy()
            self.static_temp=raw["outlets"].copy()
            self.static_flow=raw["flows"].copy()
        self.poses=np.repeat(self.pose[None,:,:],len(OFFSETS),axis=0)
        self.poses[:,self.target,:]+=OFFSETS
        self.cloud_panel=cloud_panel or panel
        cl=replay_cloud(s.model,ALL.index(self.cloud_panel),"sudden")
        self.tau=CloudField([cl],s.start).transmittance(s.model.field.xyz[:,:2],
                                                       s.start+pd.Timedelta(seconds=285))
        self.target_tau=self.tau[s.sector==self.target].mean()
        g=s.grids[0]
        self.shape=[sc.shape(x.panel,(x.cell_z-s.model.rec.bottom)/s.model.rec.height)
                    for x in s.grids]
        self.fixed=fixed
        if fixed and frozen is not None:
            self.static_mask=frozen["on"].copy()
            self.static_temp=frozen["outlets"].copy()
            self.static_flow=frozen["flows"].copy()
            if not np.array_equal(self.pose,frozen["pose"]) or np.any(self.static_mask&~s.available):
                raise ValueError("固定镜单姿态或可用清单不符")
        # Joint under-cloud state is built once for all strategies with the same
        # scene, from the static setpoints. A stress test keeps the exact old mask.
        under,under_maps=field_maps(s,self.pose,dni=s.dni*self.tau)
        clear,clear_maps=field_maps(s,self.pose)
        q_low=incident(under,g,self.static_mask)
        under_flow=load_flow(heat(q_low,g))
        # Use the initial panel temperatures as a first iterate. Subsequent
        # integer checks use the resulting under-cloud state, not this seed.
        old_on=self.static_mask.copy()
        if not fixed:
            c=sc.correction(means(self.static_temp),under_flow)
            limit=self.shape[0]*c[g.panel]
            for _ in range(sc.cfg["thermal"]["iterations"]):
                q,proposed,_=group_pick(s,sc,under,under_maps,limit,(RATED_FLOW,)*2)
                under_flow=load_flow(heat(q,g))
                old_on=proposed
                state=salt_temperatures(heat(q,g),under_flow)
                correction=sc.correction(means(state),under_flow)
                updated=self.shape[0]*correction[g.panel]
                if np.all(q<=sc.work*updated+1.e-8):
                    break
                limit=np.minimum(limit,updated)
            else:
                raise ValueError("遮云初态在本轮热工迭代内未收敛")
        if fixed:
            # Stress mode preserves the selected static salt state at window start.
            under_flow=self.static_flow.copy()
        self.initial_mask=old_on
        self.initial_flow=under_flow
        self.clear_flow=load_flow(heat(incident(clear,g,self.static_mask),g))
        self.under_flow=under_flow.copy()
        # Precompute nonanticipating candidate masks for a range of flow budgets.
        # Every actual selection below is repeated using its own evolving salt state.
        masks=[old_on,self.static_mask]
        for f in (0.,.2,.4,.6,.8,1.):
            flows=mixed(under_flow,self.clear_flow,f)
            try:
                bound=self.shape[0]*sc.correction(means(self.static_temp),flows)[g.panel]
            except ValueError:
                if fixed:
                    # No effective limits for this seed. The simulator still
                    # records the physical state and the failed domain check.
                    continue
                raise
            for reserve in ((0.,.075) if f in (0.,1.) else (0.,)):
                try:
                    _,m,_=group_pick(s,sc,clear,clear_maps,bound,flows,reserve=reserve)
                    masks.append(m)
                except RuntimeError:
                    # The 18-round trim can fail. Record this omission separately.
                    if not hasattr(self,"omitted"):
                        self.omitted=[]
                    self.omitted.append((float(f),float(reserve)))
        # Additional reductions are explicit candidate controls, not a weighting
        # of absorbed power. Use stable, radially stratified priority tiers.
        priority=(s.model.ranks+.5)/s.model.sizes[s.model.group]
        at_cloud=self.tau<.999999
        for share in (.15,.3,.5,.75,1.):
            masks.append(old_on&~(at_cloud&(priority<share)))
        for share in (.08,.18,.32,.55,1.):
            masks.append(self.static_mask&(priority>=share))
        unique={}
        for on in masks:
            controlled=np.where(self.allowed,on,old_on)&s.available
            unique[key(controlled)]=controlled
        self.masks=np.array(list(unique.values()))
        self.nm=len(self.masks)
        self.actions=np.arange(self.nm*len(OFFSETS))
        self.mask_idx=self.actions%self.nm
        self.pose_idx=self.actions//self.nm
        self.all_q=[]
        self.peaks=[]
        for i,grid in enumerate(s.grids):
            data=build_optical(s,self.poses,self.masks,self.tau,self.target,grid)
            self.all_q.append(data)
            self.peaks.append(panel_max(np.divide(data,self.shape[i],
                                where=self.shape[i]>0,out=np.where(data>0,np.inf,0.)),grid))
        power=self.all_q[0]*g.alpha*g.cell_area/1000
        self.thermal=power.reshape(len(self.actions),2,g.shape[0],16,-1).sum(axis=(2,4))
        self.initial_heat=self.thermal[0,0]
        self.initial_temp=(self.static_temp.copy() if fixed else
                           salt_temperatures(self.initial_heat,self.initial_flow))
        self.initial_id=key(old_on,self.pose,self.initial_temp,self.initial_flow,s.vector,self.tau)
        self.id=key(np.array(["clock-v2",s.signature,sc.id,self.cloud_panel,panel,str(permission),str(bool(fixed))]),
                    self.pose,self.masks,self.poses,self.tau,self.static_temp,self.initial_temp)
        self.cache={}
        self.elapsed=time.perf_counter()-start

    def mask(self,action):
        return self.masks[action%self.nm]

    def target_pose(self,action):
        return self.poses[action//self.nm]

    def query_flow(self,measured):
        return mixed(self.under_flow,self.clear_flow,measured)

    def diagnostic(self,folder):
        folder.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(folder/"control_library.npz",masks=self.masks,poses=self.poses,
                            kks=self.s.kks,ids=self.s.model.field.ids,dni_under=self.s.dni*self.tau,
                            heat=self.thermal,initial_temp=self.initial_temp,initial_flow=self.initial_flow,
                            permission=self.allowed)
        write_json(folder/"library.json",dict(input_id=self.s.signature,library=self.id,initial=self.initial_id,
            scene=self.sc.info,built_s=self.elapsed,cloud="sudden "+self.cloud_panel+" at t=285s, sun and clear DNI frozen",
            target=ALL[self.target],mask_scope=self.permission,control_options=len(self.actions),
            omitted=getattr(self,"omitted",[]),angular_step=.5,height_step=.5,
            initial_temperature=self.initial_temp,initial_flow=self.initial_flow,clear_flow=self.clear_flow,
            assumption=NOTE))
