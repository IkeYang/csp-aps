"""Replayable static V3 plans plus one fixed two-height E1 refinement."""

from __future__ import annotations

import os
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..hami import (
    PATH_INDEX,
    SALT_OUTLET_DESIGN_C,
    beams_at,
    branch_caps,
    salt_temperatures,
)
from ..hami_v3.assignment import solve
from ..hami_v3.common import (
    NAMES,
    NOTE,
    csv_out,
    heat,
    incident,
    key,
    means,
    sha,
    snapshot,
)
from ..hami_v3.static import solve_static, verify
from .resources import ensure_capacity
from .spec import OUT, ROOT, digest, read, write


@dataclass
class Plan:
    s: object
    sc: object
    pose: np.ndarray  # per mirror, azimuth degrees and local height in m
    on: np.ndarray
    flows: np.ndarray
    temp: np.ndarray  # steady outlet temperatures, train order
    q: list
    meta: dict

    @property
    def code(self):
        return self.meta["plan_id"]


def beams(s, pose, idx=None, vector=None, dni=None, *, on=None, review=None):
    # Projection can be sparse. Visibility depends on the whole scene.
    if review is None:
        review = getattr(s.model, "review", None)
    if idx is not None and (review is not None or s.model.case.shading.enabled):
        from ..hami_v3.common import subset
        return subset(beams(s, pose, vector=vector, dni=dni, on=on, review=review),idx)
    where = slice(None) if idx is None else idx
    return beams_at(
        s.model.case,
        s.model.field.xyz[where],
        pose[where, 0],
        pose[where, 1],
        s.vector if vector is None else vector,
        s.dni if dni is None else dni,
        on=on, review=review,
    )


def static_snapshot(cfg):
    s = snapshot(cfg["time"], cfg["dni"])
    if cfg.get("optics") == "joint-rect/1":
        from ..hami_shadow import ENGINEERING
        s.model.review = ENGINEERING
        s = replace(s,signature=key(np.array([s.signature,str(ENGINEERING)])))
    if cfg["unavailable"]:
        unknown = set(cfg["unavailable"]) - set(s.kks)
        if unknown:
            raise ValueError("不可用清单含未知 KKS " + str(sorted(unknown)[0]))
        valid = s.available & ~np.isin(s.kks, cfg["unavailable"])
        if not valid.any():
            raise ValueError("所有定日镜均不可用")
        s = replace(s, available=valid, signature=key(np.array([s.signature]), valid))
    return s


def dual(s, sc, pose, on, flow, outlets):
    """Freeze the other fifteen sectors. Use the V3 integer repair, without a new optimizer."""
    active = (s.sector == 0) & s.available
    idx = np.flatnonzero(active)
    if not len(idx):
        return None, "E1 无可用镜"
    g = s.grids[0]
    az, z = pose[idx[0]]
    second = 206.0 if z <= 200 else 194.0
    fixed = on & ~active
    background = incident(beams(s, pose, on=fixed), g, fixed)
    limit = sc.grid(g, s.model.rec, means(outlets), flow)
    residual = sc.work * limit - background
    capacity = branch_caps(flow) - heat(background, g)[PATH_INDEX].sum(axis=1)
    if np.any(residual < -1e-7) or np.any(capacity < -1e-7):
        return None, "冻结背景超过双点工作线，保留通过复核的单点"
    response = np.empty((len(idx), 2, len(g.panel)))
    for i, h in enumerate((z, second)):
        test = pose.copy()
        test[idx, 1] = h
        b = beams(s, test, idx, on=fixed | active)
        response[:, i] = b.grouped(g, np.arange(len(idx)), len(idx)) / 1000.0
    keep = response.max(axis=1).sum(axis=0) >= residual - 1.0e-8
    energy = (
        (response * g.alpha).reshape(len(idx), 2, g.shape[0], 16, -1).sum(axis=(2, 4)) * g.cell_area / 1000
    )
    branch = energy[:, :, PATH_INDEX].sum(axis=3)
    F = np.concatenate([response[:, :, keep], branch], axis=2)
    caps = np.maximum(0, np.r_[residual[keep], capacity])
    scores = branch.sum(axis=2)
    sol = solve(F, scores, caps)
    refined = pose.copy()
    refined[idx[sol.choice == 1], 1] = second
    mask = fixed.copy()
    mask[idx] = sol.choice >= 0
    b = beams(s, refined, on=mask)
    grid = incident(b, g, mask)
    power = heat(grid, g)
    t = salt_temperatures(power, flow)
    new = sc.grid(g, s.model.rec, means(t), flow)
    if np.any(grid > new * sc.work + 1.0e-7) or np.any(t[:, -1] > SALT_OUTLET_DESIGN_C):
        return None, "双点更新后工作线或温度不满足"
    checks, fields = verify(s, sc, b, mask, t, flow)
    if not all(c["check_pass"] for c in checks):
        return None, "双点整镜复核未通过"
    return (refined, mask, t, checks, fields), sol.status


def solve_plan(cfg, sc, progress=lambda msg: None, *, force=False):
    tic = time.perf_counter()
    s = static_snapshot(cfg)
    flow = np.array(cfg["flow"], float)
    sc.correction(np.full(16, 290.0), flow)
    version = digest(
        {
            p.name: sha(p)
            for p in [
                Path(__file__),
                *(Path(__file__).resolve().parents[1] / "hami_v3").glob("*.py"),
                *(
                    Path(__file__).resolve().parents[1] / f
                    for f in ("hami.py", "hami_study.py", "receiver.py", "optics.py", "sun.py", "hami_shadow.py", "shading.py")
                ),
            ]
        }
    )
    token = digest(dict(input=s.signature, afd=sc.id, flow=flow, mode=cfg["mode"], version=version))
    folder = OUT / "plans" / token
    folder.parent.mkdir(parents=True, exist_ok=True)
    ensure_capacity(folder.parent)
    if not force and (folder / "plan.json").is_file():
        info = read(folder / "plan.json")
        if info["token"] != token or sha(folder / "plan.npz") != info["payload_sha256"]:
            raise ValueError("静态镜单与场景版本不匹配")
        with np.load(folder / "plan.npz") as file:
            plan = Plan(
                s,
                sc,
                file["pose"],
                file["on"],
                flow,
                file["temp"],
                [file["q" + str(j)] for j in range(3)],
                info,
            )
        if np.any(plan.on & ~s.available) or key(plan.pose, plan.on) != info["plan_id"]:
            raise ValueError("缓存镜单与可用镜清单不一致")
        progress("读取已复核的静态镜单")
        return plan
    progress("按所选 AFD 重算晴空起点")
    pick, checks, fields, trials, history, _, _ = solve_static(s, sc, flows=flow)
    pose = pick.pose[s.sector].copy()
    on = pick.on.copy()
    temp = pick.outlets
    single = dict(power_mw=pick.power, online=int(on.sum()), plan_id=key(pose, on), candidate=pick.label)
    original = on.copy()
    status = "single"
    if cfg["mode"] == "dual":
        progress("固定其余 15 区，复核 E1 双点")
        trial, status = dual(s, sc, pose, on, flow, temp)
        if trial is not None:
            if heat(trial[-1][0][0], s.grids[0]).sum() >= pick.power:
                pose, on, temp, checks, fields = trial
            else:
                status = "双点未增益，保留单点"
    if not all(c["check_pass"] for c in checks) or np.any(on & ~s.available):
        raise ValueError("静态整镜复核失败")
    q = [pair[0] for pair in fields]
    info = dict(
        token=token,
        plan_id=key(pose, on),
        input_id=s.signature,
        scenario_id=sc.id,
        version=version,
        mode=cfg["mode"],
        method=status,
        single=single,
        flow=flow,
        time=s.start.isoformat(),
        dni=s.dni,
        online=int(on.sum()),
        e1=int((on & (s.sector == 0)).sum()),
        heights=np.unique(pose[on & (s.sector == 0), 1]),
        power_mw=heat(q[0], s.grids[0]).sum(),
        steady=temp,
        checks=checks,
        elapsed_s=time.perf_counter() - tic,
        notice=NOTE,
    )
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        tempdir = Path(tmp)
        np.savez_compressed(
            tempdir / "plan.npz",
            pose=pose,
            on=on,
            single=original,
            temp=temp,
            primary=pick.pose,
            q0=q[0],
            q1=q[1],
            q2=q[2],
        )
        info["payload_sha256"] = sha(tempdir / "plan.npz")
        write(tempdir / "plan.json", info)
        folder.mkdir(exist_ok=True)
        for name in ("plan.npz", "plan.json"):
            os.replace(tempdir / name, folder / name)
    return Plan(s, sc, pose, on, flow, temp, q, info)


def mirror_table(plan, folder):
    s = plan.s
    csv_out(
        Path(folder) / "mirrors.csv",
        dict(
            id=s.model.field.ids,
            kks=s.kks,
            panel=NAMES[s.sector],
            east=s.model.field.xyz[:, 0],
            north=s.model.field.xyz[:, 1],
            pivot_z=s.model.field.xyz[:, 2],
            available=s.available,
            online=plan.on,
            az_deg=plan.pose[:, 0],
            height_m=plan.pose[:, 1],
            time=s.start.isoformat(),
            dni=s.dni,
            plan_id=plan.code,
            scenario_id=plan.sc.id,
            notice=NOTE,
        ),
    )
