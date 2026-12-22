"""Validate sealed optical/thermal runs and a zipped day plan without invoking the scheduler.

Can be run on a received bundle, using the attached V3 input crosswalk. All power integrals
are from the replay heat maps, not the recorded totals. Run from the repository root.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.linalg import expm

from cspaps.hami_v3.capacity import footprints
from cspaps.hami_v3.common import NAMES, csv_out, key, sha
from cspaps.hami_v4.archive import folder_for
from cspaps.hami_v4.exchange import load_scene
from cspaps.hami_v4.plans import beams, static_snapshot
from cspaps.hami_v4.resources import limit
from cspaps.hami_v4.spec import NOTE, OUT, digest, normalize, read, write

# Read off the two crossovers independently of the solver's integer paths.
ROUTES = [["E1", "E2", "E3", "E4", "W5", "W6", "W7", "W8"], ["W1", "W2", "W3", "W4", "E5", "E6", "E7", "E8"]]
CP = 356e6 / 853.6 / (565 - 290)
INLET = 290.0


def need(condition, what):
    if not condition:
        raise ValueError(what)


def verify_day(path):
    """Check every exported KKS, live coordinate and availability flag in both representations."""
    with ZipFile(path) as z:
        manifest = json.loads(z.read("manifest.json"))
        day = json.loads(z.read("result.json"))
        rows = day["rows"]
        need(digest(rows) == day["digest"], "日计划摘要")
        data = z.read("schedule.npz")
        need(hashlib.sha256(data).hexdigest() == manifest["npz_sha256"], "数组摘要")
        with np.load(io.BytesIO(data), allow_pickle=False) as f:
            pose, on, kks, sector, avail, ids = (
                f[k] for k in ("pose", "on", "kks", "sector", "available", "mirror_id")
            )
            plans = f["plan_id"]
            times = f["time"]
            mask = f["applied"]
            need(day["day_id"] == str(f["day_id"]) == manifest["day_id"], "日期编号")
        need(len(rows) == len(on) == manifest["steps"] and len(kks) == manifest["mirrors"], "计划点和镜数")
        need(len(np.unique(kks)) == len(kks) and not np.any(on & ~avail[None, :]), "重复或不可用")
        files = sorted(k for k in z.namelist() if k.startswith("times/"))
        need(len(files) == len(rows), "缺少时刻")
        for j, (r, name) in enumerate(zip(rows, files)):
            tab = pd.read_csv(z.open(name), float_precision="round_trip")
            use = on[j]
            need(plans[j] == r["plan_id"] == key(pose[j], use) and times[j] == r["time"], "原始镜单哈希")
            need(r["online"] == int(use.sum()) and bool(r.get("applied")) == mask[j], "提前切换")
            need(tab.time.eq(times[j]).all() and tab.plan_id.eq(plans[j]).all(), "CSV 归档标识")
            for col, ref in [
                ("id", ids),
                ("kks", kks),
                ("sector", sector),
                ("online", use),
                ("available", avail),
            ]:
                need(np.array_equal(tab[col].values, ref), f"{name} {col} 顺序或数值")
            p = tab[["az_deg", "height_m"]].values
            need(np.array_equal(p[use], pose[j, use]) and np.isnan(p[~use]).all(), "瞄准点或停投")
        checks = pd.read_csv(z.open("intervals.csv"))
        final = checks.loc[~checks.superseded]
        need(len(final) == 2 * (len(rows) - 1) and (~final.passed).sum() == day["unresolved"], "区间覆盖")
        for r in rows[:-1]:
            g = final.loc[final.from_time == r["time"]]
            need(len(g) == 2 and g.plan_id.eq(r["plan_id"]).all(), "点间试验的镜单与执行版本不同")
        return dict(
            id=day["day_id"],
            sha256=sha(path),
            rows=len(rows),
            mirrors=len(kks),
            applied=int(sum(mask)),
            entries=on.size,
            checks=len(checks),
            active_intervals=len(final),
            failed_original=int((~checks.passed).sum()),
            failures_by_level={
                str(level): int((~part.passed).sum()) for level, part in checks.groupby("level")
            },
            replaced_failures=int((~checks.passed & checks.superseded).sum()),
            unresolved=day["unresolved"],
            earliest=times[0],
            last=times[-1],
            min_interstitial_left=final.min_left.min(),
            min_reference_left=min(r["min_left"] for r in rows),
            accepted=day["accepted"],
            buffer=day.get("margin", {}).get("target", 0),
            target_met=day.get("target_met", day["accepted"]),
            notice=NOTE,
        )


@lru_cache(maxsize=4096)
def propagator(rate, inventory, dt):
    # With y = T - Tin and b the constant heat input in kelvins per second,
    # exponentiate [y, b, integral(y)] together, providing a separate
    # enthalpy integral for the conservation residual of each screen.
    g = np.zeros((24, 24))
    g[:8, :8] = rate / inventory * (np.diag(np.ones(7), -1) - np.eye(8))
    g[:8, 8:16] = np.eye(8)
    g[16:, :8] = np.eye(8)
    return expm(dt * g)


def replay_thermal(scene, branch, identifier):
    """Independently propagate both salt trains. No use of the application integrator."""
    s = scene.data
    b = s["branches"][branch]
    cfg = s["cfg"]
    frames = b["frames"]
    t = np.array([f["t"] for f in frames])
    need(list(s["paths"].values()) == ROUTES, "交叉盐路次序")
    paths = np.array([[s["panels"].index(p) for p in route] for route in ROUTES])
    rec = s["receiver"]
    nz, na = s["grid"]
    area = 2 * np.pi * rec["radius"] * rec["height"] / (nz * na)
    # Primary grid consists of 16 circumferentially equal screens, coarse
    # projection, incident kW/m², common research absorptance 0.95.
    q = {
        k: v[2].reshape(-1, nz, 16, na // 16).sum(axis=(1, 3)) * area * 0.95 / 1000
        for k, v in scene.controls.items()
    }
    heat = []
    for r in frames:
        phase = r["phase"]
        j = np.clip(np.searchsorted(scene.knots, phase, side="right") - 1, 0, len(scene.knots) - 2)
        f = np.clip((phase - scene.knots[j]) / (scene.knots[j + 1] - scene.knots[j]), 0.0, 1.0)
        h = q[r["action"]]
        heat.append((1 - f) * h[j] + f * h[j + 1])
    heat = np.array(heat)
    optical_error = float(np.max(np.abs(heat.sum(axis=1) - [r["mw"] for r in frames])))
    observed = np.array([r["temp"] for r in frames])
    y = observed[0] - INLET
    inventory = cfg["inventory"]
    worst_balance = 0.0
    worst_flow = 0.0
    worst_t = 0.0
    transitions = 0
    energy = advected = stored = 0.0
    for i, dt in enumerate(np.diff(t)):
        if dt == 0:
            transitions += 1
            need(np.array_equal(observed[i], observed[i + 1]), "同秒重复推进热状态")
            continue
        for k in (0, 1):
            rate = frames[i]["flow"][k]
            target = frames[i]["delayed"][k]
            speed = cfg["up"] if target >= rate else cfg["down"]
            duration = min(dt, abs(target - rate) / speed) if speed else 0
            change = np.sign(target - rate) * speed * duration
            worst_flow = max(worst_flow, abs(rate + change - frames[i + 1]["flow"][k]))
            avg = rate + change * (1 - duration / (2 * dt))
            power = (heat[i] + heat[i + 1])[paths[k]] * 0.5e6
            x = propagator(avg, inventory, dt) @ np.r_[y[k], power / inventory / CP, np.zeros(8)]
            delta_u = inventory * CP * (observed[i + 1, k] - observed[i, k])
            net = avg * CP * np.diff(np.r_[0.0, x[16:]])
            worst_balance = max(worst_balance, np.max(abs(delta_u + net - power * dt)))
            energy += power.sum() * dt
            advected += net.sum()
            stored += delta_u.sum()
            y[k] = x[:8]
        worst_t = max(worst_t, np.max(abs(y + INLET - observed[i + 1])))
    delta = abs(energy / 3.6e9 - b["summary"]["energy"])
    need(
        worst_t < 1e-7
        and worst_balance < 0.001
        and worst_flow < 1e-7
        and delta < 1e-8
        and optical_error < 1e-8,
        f"{identifier} {branch} 热工独立校验失败",
    )
    return dict(
        name=identifier,
        run_id=s["id"],
        branch=branch,
        steps=len(t) - transitions - 1,
        transitions=transitions,
        dt=cfg["dt"],
        max_power_error_mw=optical_error,
        max_flow_error_kg_s=worst_flow,
        max_temperature_error_C=worst_t,
        max_balance_error_J=worst_balance,
        energy_mwh=energy / 3.6e9,
        integral_error_mwh=delta,
        advected_mwh=advected / 3.6e9,
        stored_mwh=stored / 3.6e9,
        notice=NOTE,
    )


def focus_cell(scene, spot, name, dest, cfg, sc, snap, branch):
    d = scene.data
    k = spot["cell"]
    g = snap.grids[spot["mesh"]]
    need(g.panel[k] == 0 and g.cell_z[k] == spot["z_m"], "E1 坐标或网格错位")
    p = 0
    shape = sc.shape(
        np.array([p]), np.array([(spot["z_m"] - d["receiver"]["bottom"]) / d["receiver"]["height"]])
    )[0]
    coefficients = {}
    for j, (on, pose, _) in scene.controls.items():
        b = beams(snap, pose)
        q = footprints(b, g.points[[k]], g.normals[[k]])[:, 0] * on
        coefficients[j] = (q, scene.unit @ q)
    output = []
    for f in d["branches"][branch]["frames"]:
        a, t = f["action"], f["phase"]
        q, vector = coefficients[a]
        flux = np.interp(t, scene.knots, vector)
        afd = shape * f["factor"][p]
        if f["tight"] and f["tight"]["mesh"] == spot["mesh"] and f["tight"]["cell"] == k:
            need(abs(flux - f["spot_q"]) < 1e-7 and abs(afd - f["spot_l"]) < 1e-7, "绑定同格结果不符")
        output.append(
            dict(
                name=name,
                id=d["id"],
                branch=branch,
                t_s=f["t"],
                side=f["side"],
                action=d["controls"][str(a)]["label"],
                plan=d["controls"][str(a)]["plan"],
                panel=spot["panel"],
                grid=spot["grid"],
                az_deg=spot["az_deg"],
                height_m=spot["z_m"],
                fd=flux,
                afd=afd,
                check=afd * d["check"],
                raw_left=afd - flux,
                check_left=afd * d["check"] - flux,
                min_all=f["left"],
                flow_a=f["flow"][0],
                out_a=f["temp"][0][-1],
                out_b=f["temp"][1][-1],
                power_mw=f["mw"],
                notice=NOTE,
            )
        )
    x = scene.frame(branch, 112)
    values = coefficients[x["record"]["action"]][0] * x["tau"]
    state = pd.DataFrame(
        dict(
            kks=snap.kks,
            sector=NAMES[snap.sector],
            on=x["mask"],
            fd=values,
            az=x["pose"][:, 0],
            height=x["pose"][:, 1],
            dni=x["dni"],
        )
    )
    return output, state


def measure(dest, ids):
    thermal = []
    tracks = []
    attribution = {}
    for label, id_ in ids.items():
        print("Replaying", label, id_, flush=True)
        scene = load_scene(folder_for(id_), id_)
        d = scene.data
        cfg, sc = normalize(d["cfg"])
        if label == "B":
            spot = d["branches"]["hold"]["summary"]["first_location"]
            write(dest / "point.json", spot)
            csv_out(
                dest / "static_checks.csv", [dict(run_id=id_, **check) for check in d["static"]["checks"]]
            )
            d75 = next(r for r in d["branches"]["aps"]["decisions"] if r["issue"] == 75)
            pred = []
            for mode, branch in [("hold", d75), ("aps", d75["selected"])]:
                req = branch["fixed"]
                need(req["spot"] == spot, "75 s 发布格不一致")
                for i, t in enumerate(req["t"]):
                    pred.append(
                        dict(
                            id=id_,
                            mode=mode,
                            issued=d75["issue"],
                            valid_s=t,
                            panel=spot["panel"],
                            fd=req["fd"][i],
                            afd=req["afd"][i],
                            left=0.95 * req["afd"][i] - req["fd"][i],
                        )
                    )
            csv_out(dest / "issue75.csv", pred)
        for branch in ["hold", "conservative", "aps"]:
            thermal.append(replay_thermal(scene, branch, label))
        if label in ("A", "B", "C", "D", "G", "combined"):
            snap = static_snapshot(cfg)
            need(
                np.array_equal(snap.kks, d["kks"]) and np.array_equal(snap.available, scene.available),
                "现场镜序不符",
            )
            for branch in ["hold", "aps", "conservative"] if label == "B" else ["hold", "aps"]:
                rows, attrib = focus_cell(scene, spot, label, dest, cfg, sc, snap, branch)
                tracks.extend(rows)
                attribution[label + "_" + branch] = attrib
    csv_out(dest / "thermal.csv", thermal)
    csv_out(dest / "same_cell.csv", tracks)
    base = attribution["B_hold"]
    tabs = base[["kks", "sector", "dni"]].copy()
    for label, v in attribution.items():
        need(
            np.array_equal(base["kks"], v["kks"]) and np.array_equal(base["dni"], v["dni"]),
            "同云同刻镜序或日照不符",
        )
        tabs[label + "_on"] = v.on
        tabs[label + "_kw_m2"] = v.fd
    tabs["released_kw_m2"] = tabs.B_hold_kw_m2 - tabs.B_aps_kw_m2
    tabs["boost_kw_m2"] = tabs.C_hold_kw_m2 - tabs.A_hold_kw_m2
    tabs["removed"] = base.on & ~attribution["B_aps"].on
    tabs["added"] = ~attribution["A_hold"].on & attribution["C_hold"].on
    tabs["t_s"] = 112
    tabs["grid"] = spot["grid"]
    tabs["az_deg"] = spot["az_deg"]
    tabs["z_m"] = spot["z_m"]
    tabs["notice"] = NOTE
    csv_out(dest / "hotspot_sources.csv", tabs.sort_values("B_hold_kw_m2", ascending=False))
    csv_out(
        dest / "hotspot_sectors.csv",
        tabs.groupby("sector", as_index=False, sort=False)[
            ["B_hold_kw_m2", "B_aps_kw_m2", "released_kw_m2", "boost_kw_m2", "removed", "added"]
        ].sum(),
    )
    rows = pd.DataFrame(tracks)
    opt = rows[rows.t_s.eq(112) & rows.side.eq("after")]
    csv_out(dest / "same_cell_112.csv", opt)
    return dict(
        spot=spot,
        removed=int(tabs.removed.sum()),
        added=int(tabs.added.sum()),
        released=float(tabs.released_kw_m2.sum()),
        additional=float(tabs.boost_kw_m2.sum()),
        branches=len(thermal),
        rows=len(tracks),
        maximum={
            k: max(t[k] for t in thermal)
            for k in thermal[0]
            if k.startswith("max_") or k == "integral_error_mwh"
        },
    )


def main():
    limit()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day")
    parser.add_argument("--index", type=Path, default=OUT / "showcase.json")
    parser.add_argument("--scope", type=Path)
    parser.add_argument("--output", type=Path, default=OUT / "validation" / "independent")
    args = parser.parse_args()
    dest = args.output
    dest.mkdir(parents=True, exist_ok=True)
    data = read(args.index)
    ids = {
        k: data[k]
        for k in (
            "B",
            "A",
            "C",
            "D",
            "G",
            "combined",
            "B-half",
            "B-quarter",
            "B-early",
            "B-fixed",
            "E-time",
            "E-space",
        )
    }
    if args.scope:
        ids.update(read(args.scope / "index.json"))
        if (args.scope / "margin.json").is_file():
            ids.update(read(args.scope / "margin.json"))
    day = verify_day(OUT / "days" / args.day / "schedule.zip")
    print(day, flush=True)
    write(dest / "day.json", day)
    summary = measure(dest, ids)
    print(summary, flush=True)
    write(dest / "checks.json", dict(**summary, day=day, ids=ids, notice=NOTE))


if __name__ == "__main__":
    main()
