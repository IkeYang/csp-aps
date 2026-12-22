"""Additional diagnostics on the executed cloud-period decisions, using the same frozen B00 input."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .capacity import exclusion,cells,read_event_initial,reachable_batches
from .common import snapshot,OUT,NOTE,means,csv_out,key
from .events import EVENT,event_sets,run_series,collect_events
from .transient import actual_beams
from .static import sector_maps


def executed_capacity():
    s=snapshot()
    rows,hotspots,details,batches=[],[],[],[]
    for prefix,source in event_sets():
        sc,_,_,_,_=read_event_initial(s,prefix)
        folder=EVENT/prefix/(prefix+"-D3")
        timeline=pd.read_csv(folder/"timeline.csv")
        at=timeline.index[timeline.time_s==0][-1]
        with np.load(folder/"trajectory.npz") as r, np.load(EVENT/prefix/"control_library.npz") as c:
            k=np.flatnonzero(r["number"]==r["state_index"][at])[0]
            mask=r["masks"][k]
            ids=r["pose_ids"][k]
            lib=SimpleNamespace(s=s,cache={},poses=c["poses"],tau=c["dni_under"]/s.dni)
            b=actual_beams(lib,mask,ids,1.)
            factors=r["factor"][at].min(axis=0)
        maps=[sector_maps(s,b,mask,g) for g in s.grids]
        limits=[sc.shape(g.panel,(g.cell_z-s.model.rec.bottom)/s.model.rec.height)*factors[g.panel]
                for g in s.grids]
        if not np.isclose(max(x.sum(axis=0).max() for x in maps),timeline.peak_kw.iloc[at],atol=1.e-7,rtol=0):
            raise ArithmeticError("D3 executed state differs from t=0+")
        arr,_=exclusion(s,prefix+"-D3",sc,mask,maps,limits)
        rows.extend(arr)
        for j in range(3):
            found,detail=cells(s,prefix+"-D3",sc,b,mask,maps[j],limits[j],j)
            hotspots.extend(found)
            details.extend(detail)
        if prefix.startswith("E-"):
            batches.extend(reachable_batches(s,sc,prefix))
    csv_out(OUT/"control_capacity_executed.csv",rows)
    csv_out(OUT/"executed_hotspots.csv",hotspots)
    csv_out(OUT/"executed_hotspot_kks.csv.gz",pd.concat(details,ignore_index=True))
    csv_out(OUT/"reachable_capacity.csv",batches)


def extend():
    with ProcessPoolExecutor(max_workers=5) as pool:
        job=pool.submit(executed_capacity)
        print(list(pool.map(run_series,event_sets()[:4])),flush=True)
        job.result()
    collect_events()


if __name__=="__main__":
    extend()
