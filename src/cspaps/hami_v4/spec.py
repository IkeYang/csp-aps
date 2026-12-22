"""Resolve V4 operating assumptions. All timestamps are Beijing civil time."""

from __future__ import annotations

import hashlib
import json
import os
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from ..hami_v3.afd import finite, preset, resolve
from ..hami_v3.common import NOTE as NOTE
from ..hami_v3.common import ROOT, json_safe, sha
from . import VERSION as VERSION

OUT = Path(os.getenv("HAMI_V4_OUT", ROOT / "results/hami_v4")).expanduser().resolve()
WEB = ROOT / "src/cspaps/data/twin"
PUMPS = {
    "constant": [0, 0, 0],
    "fast": [1, 5, 4],
    "normal": [4, 1.5, 1.2],
    "slow": [9, 0.55, 2.2],
    "custom": [4, 1.5, 1.2],
}
WEATHER = {
    "clear": "晴空运行",
    "short": "短时云遮",
    "wide": "大范围云遮",
    "local": "局部云遮",
    "break": "突发云散",
    "broken": "连续碎云",
    "custom": "自定义云影",
}
STATUS = dict(
    hold="保持运行",
    watch="关注",
    act="建议干预",
    insufficient="调节能力不足",
    invalid="无法评估",
    risk="预测存在越线",
)
DEFAULT = dict(
    optics="legacy",
    time="2026-06-21T13:42",
    dni=800.0,
    scenario="S3-P0",
    modifier="flow",
    beta=0.1,
    scope="E1",
    background="S3-P0",
    a=0.10,
    b=0.10,
    source="synthetic",
    mean_kw=1000.0,
    csv="",
    mode="dual",
    flow=[426.8, 426.8],
    initial="steady",
    initial_outlets=[],
    inventory=2000.0,
    guard_inventory=False,
    unavailable=[],
    dispatch="E1",
    weather="break",
    cloud=dict(x=170.0, y=720.0, speed=9.0, heading=90.0, radius=410.0, depth=0.9),
    pump="slow",
    delay=8,
    pump_delay=9,
    up=0.55,
    down=2.2,
    targets=[],
    boost=False,
    early=0,
    lookahead=0,
    reserve=0.60,
    dt=1.0,
    age=0.0,
    timeout=15.0,
    warning=5.0,
    tail=360,
)
# The forecast is reissued at these intervals, independent of whether any command is sent.
PERIOD, HORIZON = 15, 180


def raw(obj):
    return json.dumps(
        obj, ensure_ascii=False, default=json_safe, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def digest(obj):
    return hashlib.sha256(raw(obj).encode()).hexdigest()


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (float, np.floating)) and not np.isfinite(x):
        return None
    if isinstance(x, np.generic):
        return x.item()
    return x


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(raw(clean(obj)), encoding="utf8")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def normalize(request):
    if not isinstance(request, dict) or set(request) - set(DEFAULT) - {"pump_period", "pump_phase"}:
        raise ValueError("工况字段不匹配，请使用当前版本的配置")
    cfg = deepcopy({**DEFAULT, **request})
    if not isinstance(cfg["cloud"], dict) or set(cfg["cloud"]) - set(DEFAULT["cloud"]):
        raise ValueError("请检查云影参数")
    cfg["cloud"] = {**DEFAULT["cloud"], **cfg["cloud"]}
    for k, opts in (
        ("pump", PUMPS),
        ("optics", ("legacy","joint-rect/1")),
        ("weather", WEATHER),
        ("mode", ("dual", "single")),
        ("dispatch", ("E1", "near", "all")),
        ("initial", ("steady", "manual")),
    ):
        if not isinstance(cfg[k], str) or cfg[k] not in opts:
            raise ValueError("未知工况 " + k)
    local = pd.Timestamp(cfg["time"])
    if pd.isna(local):
        raise ValueError("日期缺失")
    local = local.tz_localize("Asia/Shanghai") if local.tz is None else local.tz_convert("Asia/Shanghai")
    cfg["time"] = local.isoformat()
    for k, lo, hi in [
        ("dni", 1, 1500),
        ("inventory", 500, 6000),
        ("delay", 1, 200),
        ("early", 0, 24),
        ("lookahead", 0, 24),
        ("reserve", 0, 1),
        ("age", 0, 86400),
        ("timeout", 0, 300),
        ("warning", 0, 500),
        ("tail", 270, 900),
    ]:
        cfg[k] = finite(cfg[k], k, lo, hi)
    if cfg["dt"] not in (0.25, 0.5, 1.0) or isinstance(cfg["dt"], bool):
        raise ValueError("步长须为 0.25、0.5 或 1 秒")
    # Browser JSON cannot preserve 1.0 vs 1. Use the same physical types for
    # the CLI, browser and archive digest, including inactive numeric fields.
    cfg["dt"] = float(cfg["dt"])
    # Archives without a fixed sampler retain the original step-tied controller.
    # An explicit period is part of the controller, even when it equals the original dt.
    period = finite(cfg.pop("pump_period", 0), "泵目标刷新周期", 0, 60)
    phase = finite(cfg.pop("pump_phase", 0), "首次刷新时间", 0, 60)
    if period or phase:
        if not 0 <= phase < period or period % cfg["dt"] or phase % cfg["dt"]:
            raise ValueError("泵目标刷新周期和首次刷新时间须为积分步长的整数倍，首次刷新时间应小于周期")
        cfg.update(pump_period=period, pump_phase=phase)
    cfg["mean_kw"] = finite(cfg["mean_kw"], "自定义平均值")
    if not isinstance(cfg["boost"], bool):
        raise ValueError("请明确是否预排补投")
    if not isinstance(cfg["guard_inventory"], bool):
        raise ValueError("请明确是否校核多档盐库存")
    if cfg["pump"] != "custom":
        cfg["pump_delay"], cfg["up"], cfg["down"] = PUMPS[cfg["pump"]]
        cfg["targets"] = []
    else:
        for k, limit in (("pump_delay", 100), ("up", 50), ("down", 50)):
            cfg[k] = finite(cfg[k], k, 0, limit)
    for k in ("delay", "early", "lookahead", "tail", "pump_delay"):
        if int(cfg[k]) != cfg[k]:
            raise ValueError(k + " 需要整数秒")
        cfg[k] = int(cfg[k])
    for k, lo, hi in (
        ("x", -3000, 3000),
        ("y", -3000, 3000),
        ("speed", 0, 65),
        ("heading", 0, 360),
        ("radius", 50, 2200),
        ("depth", 0, 1),
    ):
        cfg["cloud"][k] = finite(cfg["cloud"][k], k, lo, hi)
    flow = np.asarray(cfg["flow"], float)
    if flow.shape != (2,) or not np.isfinite(flow).all() or np.any((flow <= 0) | (flow > 426.8)):
        raise ValueError("请输入两路初始流量，范围为 0 至 426.8 kg/s，不能为零")
    cfg["flow"] = flow.tolist()
    if cfg["initial"] == "manual":
        arr = np.asarray(cfg["initial_outlets"], float)
        if arr.shape != (2, 8) or not np.isfinite(arr).all():
            raise ValueError("请按两条串联路线分别提供 8 屏的初始出口温度")
        cfg["initial_outlets"] = arr.tolist()
    else:
        cfg["initial_outlets"] = []
    if not isinstance(cfg["unavailable"], list) or any(not isinstance(k, str) for k in cfg["unavailable"]):
        raise ValueError("请输入不可用 KKS 清单")
    cfg["unavailable"] = sorted(set(cfg["unavailable"]))
    if cfg["targets"]:
        a = np.array(cfg["targets"], float)
        if (
            a.ndim != 2
            or a.shape[1] != 3
            or not np.isfinite(a).all()
            or a[0, 0] != 0
            or np.any(np.diff(a[:, 0]) <= 0)
            or a[:, 0].max() > cfg["tail"]
            or np.any((a[:, 1:] <= 0) | (a[:, 1:] > 426.8))
        ):
            raise ValueError("自定义目标流量按秒、A 路、B 路填写，首秒为 0，严格递增且各路在 (0,426.8] 内")
        cfg["targets"] = a.tolist()
    if cfg["age"] > 15:
        raise ValueError("无法评估 · 分路流量数据已过期，研究时效为 15 秒")
    if cfg["timeout"] <= 0:
        raise TimeoutError("无法评估 · 预测计算预算已用尽")
    spec = preset(
        cfg["scenario"],
        scope=cfg["scope"],
        beta=cfg["beta"],
        background=cfg["background"],
        state_modifier=cfg["modifier"],
        thermal=dict(a=cfg["a"], b=cfg["b"]),
        source=cfg["source"],
    )
    if cfg["source"] in ("csv", "custom"):
        spec["mean_kw"] = cfg["mean_kw"]
    if cfg["source"] == "csv":
        spec["csv"] = cfg["csv"]
    sc = resolve(spec)
    cfg["beta"] = sc.cfg["beta"]
    for k in ("a", "b"):
        cfg[k] = sc.cfg["thermal"][k]
    # Pre-joint archives are hashed without this key. Never re-sign or
    # reinterpret a historical scene as a joint-occlusion calculation.
    if "optics" not in request:
        cfg.pop("optics")
    return cfg, sc


def source_hash():
    folder = Path(__file__).parent
    paths = [
        *folder.glob("*.py"),
        *folder.with_name("hami_v3").glob("*.py"),
        *(
            folder.parent / name
            for name in ("hami.py", "hami_study.py", "sun.py", "receiver.py", "optics.py", "hami_shadow.py", "shading.py")
        ),
    ]
    return digest({p.relative_to(ROOT).as_posix(): sha(p) for p in paths})


def case(name):
    if name in ("P-025", "P-1", "P-2", "P-5", "P-15"):
        return dict(case("G"), pump_period=0.25 if name=="P-025" else float(name[2:]), pump_phase=0.0)
    if name in ("W-near", "W-all", "W-guard"):
        return dict(case("E-space"), tail=900, dispatch="near" if name=="W-near" else "all",
                    dt=1.0 if name=="W-near" else .25, guard_inventory=name=="W-guard")
    examples = {
        "A": dict(pump="constant"),
        "B": dict(pump="slow"),
        "C": dict(pump="constant", boost=True),
        "D": dict(pump="slow", boost=True),
        "G": dict(guard_inventory=True, dt=0.25),
        "combined": dict(modifier="combined", scenario="S2-P1"),
        "E-time": dict(delay=145, pump="slow"),
        "E-space": dict(weather="wide", scope=["E1", "W1"], cloud=dict(depth=0.54)),
        "clear": dict(weather="clear", pump="constant"),
        "short": dict(weather="short", pump="constant"),
        "F-age": dict(age=45),
        "F-timeout": dict(timeout=0),
        "F-domain": dict(flow=[95, 426.8]),
    }
    if name not in examples:
        raise ValueError("未定义演示工况")
    return examples[name].copy()
