#!/usr/bin/env python3
"""Spot-grid precision, optical deltas and rolling cloud decisions."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from cspaps.hami import PATH_INDEX
from cspaps.hami_v3.common import incident
from cspaps.hami_v4.physics import advance, pump_ramp
from cspaps.hami_v4.plans import beams
from cspaps.hami_v5.forecast import Forecast, Seed
from cspaps.hami_v5.gpu_optics import GPU_MARGIN_KW, Projector
from cspaps.hami_v5.model import Control, DayModel, delayed_target


def state(model, start, weather, seconds):
    group = model.target(start)
    row = model.optical(start, group, weather)
    temp = model.initial_thermal(row)
    flow = model.flow
    trace = [(start-120, tuple(flow)), (start, tuple(model.setpoint(row, weather)))]
    for sec in range(start+1, start + seconds + 1):
        light = model.optical(sec, group, weather)
        demand = model.setpoint(light, weather)
        cmd = delayed_target(trace, sec-1, weather.settings["pump_delay"])
        ramp, mid = pump_ramp(flow,np.stack([cmd,cmd]),1,weather.settings["up"],weather.settings["down"])
        temp = advance(np.array([0.,1.]),temp,mid,np.stack([row.heat_mw,light.heat_mw]),
                       model.inventory,PATH_INDEX)[-1]
        flow, row = ramp[-1], light
        trace.append((sec, tuple(demand)))
    clock, commands = zip(*trace)
    return Seed(start+seconds, row, temp, flow, clock, commands, weather,
                "VT-NUMERICS", 76, time.time(), weather.version)


def check_projection(m, gpu):
    weather = m.weather({"weather":"break","pump":"slow"},13.7*3600,1)
    k = Projector(m.s.grids)
    if gpu and not k.enabled:
        raise RuntimeError("GPU optics unavailable")
    expected = []
    for t in (7*3600+1200, 9*3600+1800, 10*3600+2700, 12*3600+900, 13.7*3600+75,
              13.7*3600+111, 15*3600+420, 17*3600+700, 19*3600+1200):
        p=m.target(t)
        vec,dni=m.solar(t)
        tr,*_=weather.sample(t)
        b=beams(m.s,p.pose,vector=vec,dni=dni,on=p.on,review=m.review)
        b.power*=tr
        exact = tuple(incident(b,m.s.grids[j],p.on) for j in range(3))
        mark=time.perf_counter()
        projected = k.project(b,p.on,(0,1,2))
        elapsed=time.perf_counter()-mark
        errors=[float(np.max(np.abs(a-q))) for a,q in zip(exact,projected)]
        level=[float(np.max(q)) for q in projected]
        errors.append(float(np.max(abs(k.witness(m.witness,b,p.on)-incident(b,m.witness,p.on)))))
        assert errors[-1]<1.e-7 and max(errors)<GPU_MARGIN_KW / 2,errors
        if gpu and not k.enabled:
            raise RuntimeError("GPU projection fell back to CPU")
        expected.append(dict(time=m.civil(t),maxErrorKw=errors,peakFD=level,cuda=k.enabled,elapsed=elapsed))
    t=13.7*3600+97
    base=m.target(t)
    s=m.optical(t,base,weather,(0,1,2))
    idx=np.flatnonzero(base.on&(m.s.sector==0))
    on=base.on.copy();on[idx[:125]]=False
    pose=base.pose.copy()
    pose[idx[125:169],1]=194
    ctrl=Control.new(pose,on,base.slot)
    variant=m.variant(s,ctrl,(0,1,2))
    full=m.optical(t,ctrl,weather,(0,1,2))
    err=[float(np.max(np.abs(a-b))) for a,b in zip(variant.q,full.q)]
    err.append(float(np.max(np.abs(variant.audit-full.audit))))
    assert max(err)<1e-8,err
    return dict(samples=expected,deltaErrorKw=err)


def check_forecasts(m, gpu):
    b=Forecast(m,4)
    rows=[]
    try:
        t=13*3600+42*60
        for key,pump in enumerate(("constant","slow"), 2):
            w=m.weather(dict(weather="break",pump=pump),t,key)
            seed=state(m,t,w,75)
            out=b.run(seed); predictions=out.pop("previews")
            assert out["elapsed"]<15.0, out
            assert bool(out["hold"]["first"])==(pump=="slow"),out
            if pump=="slow":
                assert out["option"],out
                assert out["option"]["origin"]=="aps",out
                assert out["option"]["forecast"]["feasible"],out
                assert len(out["option"]["indices"])>0,out
                assert all(m.s.sector[i]==0 for i in out["option"]["indices"]),out
            else:
                assert out["state"] in ("hold","watch") and out.get("option") is None, out
            previews={k:{str(offset):float(v.cold[v.sample(offset)]) for offset in (0,30,60,120,180)}
                      for k,v in predictions.items() if v.valid}
            rows.append(dict(pump=pump,flow=seed.flow.tolist(),previews=previews,**out))
    finally:
        b.close()
    return rows


def main():
    a=argparse.ArgumentParser()
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--gpu",action="store_true")
    a.add_argument("--projection-only",action="store_true")
    args=a.parse_args()
    if args.gpu:
        os.environ.setdefault("HAMI_V5_GPU_OPTICS","1")
    m=DayModel()
    p=check_projection(m,args.gpu)
    log=dict(gpu=args.gpu, projection=p)
    if not args.projection_only:
        log["forecasts"]=check_forecasts(m,args.gpu)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(log,ensure_ascii=False,indent=2)+"\n", encoding="utf-8")
    print("max grid error", max(max(v["maxErrorKw"]) for v in p["samples"]),
          "delta error",max(p["deltaErrorKw"]),
          [(v["pump"],v["state"], v["elapsed"]) for v in log.get("forecasts",[])])


if __name__=="__main__":
    main()
