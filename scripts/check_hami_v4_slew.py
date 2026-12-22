"""Independent full-field and return-clock checks for the E1 motion study.

This is an offline sensitivity, with the original weather and pump recorded ahead of time.
No shifted return is a new APS recommendation or a swept-withdrawal certificate.
"""

from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from cspaps.hami_v3.capacity import footprints
from cspaps.hami_v3.common import NOTE, csv_out, heat, incident, means, sha
from cspaps.hami_v4.archive import folder_for
from cspaps.hami_v4.exchange import load_scene
from cspaps.hami_v4.inventory import inventories, tail_check
from cspaps.hami_v4.physics import environment, simulate
from cspaps.hami_v4.plans import beams
from cspaps.hami_v4.refine import reconstruct, saved
from cspaps.hami_v4.resources import limit
from cspaps.hami_v4.slew import (
    FINE,
    eligible,
    motion_bank,
    path_environment,
    require,
    subset_clock,
)
from cspaps.hami_v4.spec import OUT, read, write


def angles(src, table, idx, dest):
    # Use a rotation vector (axis x angle) as an independent path construction.
    m = src.data["motion"]
    t = src.data["branches"]["aps"]["commands"]
    a = src.frame("aps", t[0]["start"])
    b = src.frame("aps", t[0]["effective"])
    left = a["normals"][idx]
    right = b["normals"][idx]
    cross = np.cross(left, right)
    scale = np.linalg.norm(cross, axis=1)
    angle = np.arctan2(scale, np.sum(left * right, axis=1))
    axis = cross / scale[:, None]
    mat = table.sort_values(["second", "index"])
    n = mat[["nx", "ny", "nz"]].to_numpy().reshape(-1, len(idx), 3)
    times = np.unique(mat.second)
    u = np.clip((times - t[0]["start"]) / m["duration"], 0, 1) - np.clip(
        (times - t[1]["start"]) / m["duration"], 0, 1
    )
    progress = np.polyval([6, -15, 10, 0, 0, 0], u)
    w = progress[:, None, None] * axis[None, :, :] * angle[None, :, None]
    opts = Rotation.from_rotvec(w.reshape(-1, 3)).apply(np.tile(left, (len(times), 1))).reshape(n.shape)
    error = float(np.max(np.abs(n - opts)))
    # Optical law from geometric hit points, independent of the quadratic intersection helper.
    radius = src.data["receiver"]["radius"]
    az = np.radians(mat.az_deg.to_numpy())
    xyz = np.column_stack([radius * np.sin(az), radius * np.cos(az), mat.z_m]).reshape(n.shape)
    out = xyz - src.xyz[idx][None, :, :]
    out /= np.linalg.norm(out, axis=-1, keepdims=True)
    optical = float(np.max(np.abs(out + src.sun - 2 * n * np.sum(n * src.sun, axis=-1, keepdims=True))))
    max_display = 0.0
    for j, time in enumerate(times):
        if time % m["display_dt"] == 0:
            f = src.frame("aps", time)
            max_display = max(max_display, float(np.abs(f["normals"][idx] - opts[j]).max()))
            require(np.array_equal(f["mask"], a["mask"]), "在投镜单已改变")
    require(max(error, optical, max_display) < 1e-10 and len(table) == len(idx) * len(times), "姿态反射复原")
    return dict(
        rows=len(table),
        times=len(times),
        normal_error=error,
        reflected_error=optical,
        display_error=max_display,
    )


def direct(scene, bank, idx, dest):
    # Full accumulation from all mirrors. Do not use the trajectory's incremental base or compact map.
    table = []
    motion = scene.data["motion"]
    rec = bank.s.model.rec
    focus = motion["worst"]
    cell = focus["cell"]
    samples = [
        0,
        94,
        95.5,
        96,
        97.96875,
        98,
        112,
        139,
        140,
        141,
        142,
        142.25,
        142.28125,
        142.3125,
        142.96875,
        143,
        154,
        360,
    ]
    ids = {i: scene.data["kks"][i] for i in idx}
    parts = []
    same = []
    for mode in ["fixed", "aps"]:
        for t in samples:
            r = scene.frame(mode, t)
            d = r["record"]
            require(abs(t - d["t"]) < 1.0e-10, "未取到指定时刻")
            b = beams(bank.s, r["pose"], dni=r["dni"])
            b.power *= r["mask"]
            physical = 0.0
            negative = np.inf
            peak = -1.0
            for j, grid in enumerate(bank.s.grids):
                q = incident(b, grid)
                if j == 0:
                    require(np.max(np.abs(q - r["fd"].ravel())) < 1.0e-7, "与展示热图不符")
                    physical = heat(q, grid).sum()
                loc = bank.sc.grid(grid, rec, means(np.array(d["temp"])), np.array(d["flow"]))
                gap = bank.sc.check * loc - q
                negative = min(negative, float(np.min(gap)))
                peak = max(peak, float(q.max()))
                if j == focus["mesh"]:
                    value = footprints(b, grid.points[[cell]], grid.normals[[cell]])[:, 0]
                    require(abs(value.sum() - q[cell]) < 1.0e-7, "热点未闭合")
                    same.append(
                        dict(
                            branch=mode,
                            t=t,
                            cell=cell,
                            panel=focus["panel"],
                            grid=focus["grid"],
                            z_m=focus["z_m"],
                            az_deg=focus["az_deg"],
                            q_kw_m2=q[cell],
                            afd_kw_m2=loc[cell],
                            margin=gap[cell],
                            twelve_kw_m2=value[idx].sum(),
                            rest_kw_m2=value.sum() - value[idx].sum(),
                        )
                    )
                    for i in idx:
                        parts.append(
                            dict(
                                branch=mode,
                                t=t,
                                kks=ids[i],
                                dni=r["dni"][i],
                                aim_az=r["pose"][i, 0],
                                aim_z=r["pose"][i, 1],
                                q_kw_m2=value[i],
                            )
                        )
            table.append(
                dict(
                    branch=mode,
                    t=t,
                    peak=peak,
                    margin=negative,
                    power=physical,
                    err_left=abs(d["left"] - negative),
                    err_mw=abs(d["mw"] - physical),
                    err_peak=abs(peak - d["fd"]),
                )
            )
    row = dict(
        states=len(table),
        cells=sum(g.panel.size for g in bank.s.grids) * len(table),
        **{k: max(r[k] for r in table) for k in ("err_left", "err_mw", "err_peak")},
    )
    require(max(row[k] for k in ("err_left", "err_mw", "err_peak")) < 1e-7, "直接叠加偏差")
    subset = {r["branch"]: r for r in same if r["t"] == motion["tight_s"]}
    require(
        len(subset) == 2 and abs(subset["aps"]["rest_kw_m2"] - subset["fixed"]["rest_kw_m2"]) < 1e-8,
        "背景发生变化",
    )
    return dict(**row, focus=subset), {"direct": table, "witness": same, "members": parts}


def return_test(src, parent, ids, idx, ref):
    # During the entire return perturbation the cloud is clear. Shift the trajectory
    # only, not the exogenous flow/AFD clock or thermal states. Before 112 s the
    # weather/movement must remain exactly as recorded.
    lib, _, _ = motion_bank(src, parent, ids, idx, print, export=False)
    period = parent.cfg["tail"]
    clear = lib.sky.knots[-1]
    cmd = src.data["branches"]["aps"]["commands"][1]
    require(cmd["start"] - 15 > clear and np.all(lib.sky.trans[-1] == 1.0), "云下不能作平移复算")
    require(parent.cfg["initial"] == "steady", "初态")
    view = subset_clock(parent, FINE)
    env = environment(view, period)
    moving = subset_clock(lib, FINE)
    results = []
    trials = sorted(
        set([-15, -12, -10, -8, -6, 10, 15, 30, *np.arange(-5, 5.125, 0.125), *np.arange(-3.5, -3.0, FINE)])
    )
    for delta in trials:
        require(delta % FINE == 0 and cmd["effective"] + delta < period - 30, "动作时钟")
        # Change the mapping into the precomputed, already clear response, never the physical t.
        t = np.where(env.t < clear, env.t, np.clip(env.t - delta, clear, period))
        alt = path_environment(replace(env, t=t), moving)
        alt = replace(alt, t=env.t)
        fixed = [
            (c["effective"] + (delta if j else 0), ids.index(c["action"]))
            for j, c in enumerate(src.data["branches"]["aps"]["commands"])
        ]
        for branch, env_, base, events in [("aps", alt, moving, []), ("fixed", env, view, fixed)]:
            for j, b in enumerate(inventories(base)):
                run = simulate(b, env_, 0, period, 0, parent.plan.temp, events)
                s = run.summary
                short, _ = tail_check(b, run, False)
                kg = b.cfg["inventory"]
                if not delta:
                    logged = next(
                        r
                        for r in ref["records"]
                        if r["branch"] == branch and r["dt"] == FINE and r["kg"] == kg
                    )
                    require(
                        all(abs(s[k] - logged[k]) < 1e-7 for k in ("peak_a", "energy", "min_left")),
                        "复算基准错位",
                    )
                results.append(
                    dict(
                        offset_s=delta,
                        branch=branch,
                        kg=kg,
                        nominal=j == 0,
                        effective=cmd["effective"] + delta,
                        start=cmd["start"] + delta,
                        tight_s=s["tight_s"],
                        panel=s["worst"]["panel"],
                        margin=s["min_left"],
                        raw=s["min_raw"],
                        first=s["first"],
                        constraint=s["first_constraint"],
                        peak=max(s["peak_a"], s["peak_b"]),
                        optical_s=s["optical_s"],
                        temperature_s=s["temperature_s"],
                        valid=s["valid"],
                        truncated=short,
                        passed=bool(s["passed"] and not short),
                        energy=s["energy"],
                    )
                )
        print("回瞄时钟", delta, results[-10]["margin"], results[-5]["margin"], flush=True)
    return results


def main():
    limit()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id")
    args = parser.parse_args()
    m = load_scene(folder_for(args.id), args.id)
    motion = m.data["motion"]
    src = load_scene(folder_for(motion["source"]), motion["source"], motion["source_sha"])
    idx = eligible(src)
    require(list(idx) == motion["indices"], "原始镜组不符")
    ref = saved(args.id, m.signature)
    folder = folder_for(args.id)
    meta = read(folder / "manifest.json")
    require(meta["files"]["motion.csv"] == sha(folder / "motion.csv"), "轨迹校验")
    tag = dict(
        run=args.id,
        scene_sha=m.signature,
        original=motion["source"],
        source_sha=motion["source_sha"],
        notice=NOTE,
    )
    dest = OUT / "validation" / "slew" / args.id
    dest.mkdir(parents=True, exist_ok=True)
    angle = angles(m, pd.read_csv(folder / "motion.csv"), idx, dest)
    print(angle, flush=True)
    bank, ids = reconstruct(src, print)
    full, rows = direct(m, bank, idx, dest)
    print(full, flush=True)
    for k, v in rows.items():
        csv_out(dest / (k + ".csv"), [dict(**tag, **r) for r in v])
    trials = return_test(src, bank, ids, idx, ref)
    csv_out(dest / "delay.csv", [dict(**tag, **r) for r in trials])
    event = [r for r in trials if r["branch"] == "aps" and r["nominal"]]
    summary = dict(
        **tag,
        review=ref["seal"],
        angles=angle,
        optical=full,
        rows=len(trials),
        last_failed=max((r["offset_s"] for r in event if not r["passed"]), default=None),
        first_passed=min((r["offset_s"] for r in event if r["passed"]), default=None),
        files={name: sha(dest / name) for name in ["direct.csv", "witness.csv", "members.csv", "delay.csv"]},
    )
    write(dest / "checked.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
