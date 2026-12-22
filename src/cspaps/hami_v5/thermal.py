"""Offline two-train energy audit, independent of the APS recurrence.

Each interval uses its own mixed-volume matrix exponential. The ninth state
integrates the exiting enthalpy above inlet and checks conservation without
subtracting two APS heat totals. No tube, wall, stress or life inference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from ..hami import PANEL_NAMES, SALT_CP_J_KG_K, SERIES_PATHS
from ..hami_v3.common import sha
from ..hami_v4.spec import clean, digest, read, write

VERSION = "hami-thermal-exchange/1"
UNITS = dict(
    t="s",
    absorbed="MW",
    loss="MW",
    flow="kg/s",
    mass="kg",
    cp="J/(kg K)",
    temp="degC",
    energy="MJ",
    fd="kW/m2 incident",
)
# Explicit, independently checked process drawing order (not compass order).
ORDER = (("E1", "E2", "E3", "E4", "W5", "W6", "W7", "W8"), ("W1", "W2", "W3", "W4", "E5", "E6", "E7", "E8"))
NEEDS = dict(
    peakWallC="管号、管距、涂层、壁温测点、管内换热与外损",
    differentialExpansionMm="邻管流向、分流、支承位置与热膨胀曲线",
    stressMPa="管壁温度场、材料与约束、焊缝和瞬态应力模型",
    fatigueFraction="设计准则、循环计数、蠕变疲劳曲线与寿命履历",
)


def path_indices(panels, paths):
    routes = tuple(tuple(paths[k]) for k in ("A", "B"))
    if (
        set(paths) != {"A", "B"}
        or routes != ORDER
        or tuple(panels) != PANEL_NAMES
        or sorted(routes[0] + routes[1]) != sorted(panels)
    ):
        raise ValueError("圆周屏序、第四屏换侧或出口与流程图不符")
    return np.array([[panels.index(name) for name in route] for route in routes])


def audit(
    t,
    heat,
    flow,
    initial,
    mass,
    *,
    losses=None,
    total=None,
    panels=PANEL_NAMES,
    paths=SERIES_PATHS,
    cp=SALT_CP_J_KG_K,
    inlet=290.0,
):
    t, q, rates, initial = map(lambda v: np.asarray(v, float), (t, heat, flow, initial))
    n = len(t)
    routes = path_indices(panels, paths)
    loss = np.zeros_like(q) if losses is None else np.asarray(losses, float)
    if (
        n < 2
        or t.shape != (n,)
        or (np.diff(t) < 0).any()
        or t[-1] <= t[0]
        or q.shape != (n, 16)
        or loss.shape != q.shape
        or rates.shape not in ((n, 2), (n - 1, 2))
        or initial.shape != (2, 8)
        or not all(np.isfinite(a).all() for a in (q, loss, rates, initial, t, [cp, inlet, mass]))
        or min(mass, cp) <= 0
        or (rates <= 0).any()
        or (q < 0).any()
        or (loss < 0).any()
    ):
        raise ValueError("时钟、光热输入、库存或通盐流量无效，不能复核")
    if total is not None and (
        np.shape(total) != (len(rates),) or not np.allclose(rates.sum(axis=1), total, rtol=0, atol=1e-8)
    ):
        raise ValueError("分流与总流量不守恒")
    temp = np.empty((n, 2, 8))
    temp[0] = initial
    out = np.zeros((n - 1, 2))
    dt = np.diff(t)
    inputs = (q[:-1] + q[1:]) * 0.5
    net = inputs - (loss[:-1] + loss[1:]) * 0.5
    for i, h in enumerate(dt):
        if h == 0:
            temp[i + 1] = temp[i]
            continue
        for branch, route in enumerate(routes):
            flow_kg = rates[i, branch]
            op = np.zeros((10, 10))
            op[:8, :8] = (np.eye(8, k=-1) - np.eye(8)) * (flow_kg / mass)
            op[:8, 9] = net[i, route] * 1.0e6 / (mass * cp)
            op[8, 7] = flow_kg * cp / 1.0e6
            solved = expm(op * h) @ np.r_[temp[i, branch] - inlet, 0.0, 1.0]
            temp[i + 1, branch] = solved[:8] + inlet
            out[i, branch] = solved[8]
    supplied = net[:, routes].sum(axis=2) * dt[:, None]
    stored = np.diff(temp.sum(axis=2), axis=0) * mass * cp / 1.0e6
    residual = supplied - stored - out
    return dict(
        temp=temp,
        peakC=temp[:, :, -1].max(axis=0),
        endC=temp[-1, :, -1],
        absorbedMJ=(inputs[:, routes].sum(axis=2) * dt[:, None]).sum(axis=0),
        netInputMJ=supplied.sum(axis=0),
        storedMJ=stored.sum(axis=0),
        deliveredMJ=out.sum(axis=0),
        residualMJ=residual.sum(axis=0),
        maxStepResidualMJ=float(abs(residual).max()),
        massBasis="实测总量与分路核对" if total is not None else "仅分路模拟，缺独立总流量",
    )


def export(scene, branch, folder):
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=False)
    d = scene.data
    frames = d["branches"][branch]["frames"]
    cfg = d["cfg"]
    t = np.array([f["t"] for f in frames])
    flows = np.array([f["flow"] for f in frames])
    delayed = np.array([f["delayed"] for f in frames])
    # Reconstruct finite pump arrivals from clock, target and ramp speeds.
    gap = delayed[:-1] - flows[:-1]
    speed = np.where(gap > 0, cfg["up"], cfg["down"])
    dt = np.diff(t)[:, None]
    ramp = np.minimum(dt, np.divide(abs(gap), speed, out=np.zeros_like(gap), where=speed > 0))
    mean = flows[1:] - (flows[1:] - flows[:-1]) * np.divide(ramp, 2 * dt, out=np.zeros_like(gap), where=dt > 0)
    if (abs(flows[1:] - flows[:-1]) > speed * dt + 1.0e-8).any():
        raise ValueError("分路流量与爬坡假设冲突")
    geometry = d["receiver"]
    shape = tuple(d["grid"])
    alpha = float(geometry.get("absorptivity", 0.95))
    weight = alpha * 2 * np.pi * geometry["radius"] * geometry["height"] / np.prod(shape) / 1000.0
    maps = []
    load = []
    for f in frames:
        j, k = scene._field_index(f)
        u = np.clip((f["phase"] - scene.knots[j]) / (scene.knots[j + 1] - scene.knots[j]), 0.0, 1.0)
        q = scene.controls[f["action"]][2]
        value = q[k] * (1 - u) + q[k + 1] * u
        maps.append(value)
        load.append(value.reshape(shape[0], 16, -1).sum(axis=(0, 2)) * weight)
    power = np.array(load)
    delta = float(np.max(abs(power.sum(axis=1) - np.array([f["mw"] for f in frames]))))
    if delta > 1.0e-6:
        raise ValueError("组合光斑面积积分与封存总功率不一致，请确认吸收率")
    np.savez_compressed(
        root / "surface.npz",
        fd=np.asarray(maps),
        t=t,
        flow=flows,
        meanFlow=mean,
        absorbed=power,
        loss=np.zeros_like(power),
        initial=frames[0]["temp"],
        actions=[f["action"] for f in frames],
        reference=[f["temp"] for f in frames],
    )
    obj = dict(
        schema=VERSION,
        units=UNITS,
        run=d["id"],
        sha=scene.signature,
        branch=branch,
        grid=shape,
        files={"surface.npz": sha(root / "surface.npz")},
        paths=d["paths"],
        panels=d["panels"],
        receiver=geometry,
        inlet=290.0,
        inventoryPerPanel=cfg["inventory"],
        cp=SALT_CP_J_KG_K,
        maxPowerResidualMW=delta,
        alpha=alpha,
        source="封存模拟，双路各八个等库存单元",
        assumptions=[
            "全屏组合光斑，圆柱等面积格",
            "常比热，外损取零，未计缓冲罐补流",
            "历史档缺吸收率按 0.95 并反查总功率" if "absorptivity" not in geometry else "场景吸收率",
        ],
        requirements=NEEDS,
        gridOrder="bottom to top, clockwise from north, half-cell centres",
        step="相邻行时间相同为跳变左右态，零积分。正时段使用两端均热与泵区间均流。",
    )
    write(root / "input.json", dict(obj, inputId=digest(obj)))
    return root


def verify_input(root):
    root = Path(root)
    obj = read(root / "input.json")
    stamp = obj.pop("inputId")
    if (
        obj["schema"] != VERSION
        or obj["units"] != UNITS
        or stamp != digest(obj)
        or obj["files"] != {"surface.npz": sha(root / "surface.npz")}
    ):
        raise ValueError("热工交换版本、单位、输入编号或文件摘要不匹配")
    path_indices(obj["panels"], obj["paths"])
    return dict(obj, inputId=stamp)


def forward(root):
    obj = verify_input(root)
    with np.load(Path(root) / "surface.npz", allow_pickle=False) as a:
        r = audit(
            a["t"],
            a["absorbed"],
            a["meanFlow"],
            a["initial"],
            obj["inventoryPerPanel"],
            losses=a["loss"],
            panels=obj["panels"],
            paths=obj["paths"],
            cp=obj["cp"],
            inlet=obj["inlet"],
        )
        error = float(np.max(abs(r.pop("temp") - a["reference"])))
    return clean(
        dict(
            schema=VERSION,
            inputId=obj["inputId"],
            units=UNITS,
            model="two-train-expm/1",
            validatedPlant=False,
            deltaC=error,
            thermal=r,
            matched=error <= 1.0e-6 and r["maxStepResidualMJ"] <= 1.0e-7,
            mechanical={k: dict(value=None, status="未验证", missing=v) for k, v in NEEDS.items()},
        )
    )


def readback(root, result):
    obj = verify_input(root)
    r = read(result)
    if (
        r["schema"] != VERSION
        or r["units"] != UNITS
        or r["inputId"] != obj["inputId"]
        or not isinstance(r["model"], str)
        or not r["model"]
        or set(r["mechanical"]) != set(NEEDS)
    ):
        raise ValueError("回读版本、单位、工况、模型或证据字段不匹配")
    for k in ("peakC", "endC", "absorbedMJ", "netInputMJ", "storedMJ", "deliveredMJ", "residualMJ"):
        v = np.asarray(r["thermal"][k], float)
        if v.shape != (2,) or not np.isfinite(v).all():
            raise ValueError("双路输出无效 " + k)
    reference = forward(root)
    other = {
        k: (np.asarray(r["thermal"][k]) - reference["thermal"][k]).tolist()
        for k in ("peakC", "endC", "netInputMJ")
    }
    for k, note in NEEDS.items():
        v = r["mechanical"][k]
        if v.get("value") is not None and (not v.get("evidence") or not np.isfinite(float(v["value"]))):
            raise ValueError("缺少独立模型证据 " + note)
    return dict(
        model=r["model"],
        inputId=obj["inputId"],
        deltaToMixedModel=other,
        verifiedPlant=False,
        unverified=NEEDS,
        notice="回读只核对协议和双路差值。管壁、应力、疲劳均未独立核准。",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", default="B")
    p.add_argument("--branch", default="aps")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--readback", type=Path)
    args = p.parse_args()
    if args.readback:
        print(json.dumps(readback(args.out, args.readback), ensure_ascii=False))
        return
    from .catalog import scene

    root = export(scene(args.case), args.branch, args.out)
    result = forward(root)
    write(root / "reference.json", result)
    write(root / "readback.json", readback(root, root / "reference.json"))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["matched"]:
        raise SystemExit("独立积分与封存热工结果有差异")


if __name__ == "__main__":
    main()
