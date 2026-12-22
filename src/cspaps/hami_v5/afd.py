"""V5 synthetic AFD editor. The V3/V4 solver is the only source of curve values."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..hami import SERIES_PATHS
from ..hami_v3.afd import ALL, BOOK, MODES
from ..hami_v3.common import means
from ..hami_v4.spec import WEATHER, clean, normalize, read

FIELDS = ("scenario", "scope", "background", "beta", "modifier", "a", "b")
TRIAL = re.compile(r"AFD-[0-9]{8}-[0-9]{6}-[A-F0-9]{6}")
PUMPS = dict(constant="恒流", fast="快速响应", normal="正常响应", slow="慢速响应")
MODIFIERS = dict(off_fixed="固定限值", flow="流量修正", temperature="温度修正", combined="温流联合")
# These are hypotheses to explore independently of the weather, not site-derived pairings.
PROFILES = [
    ("额定稳态", "S3-P0", "off_fixed", "全高等限，作为固定基线"),
    ("云散低流量", "S3-P0", "flow", "观察泵未恢复时的余量"),
    ("下部受限", "S2-P1", "combined", "限制屏底，叠加温流变化"),
    ("上部受限", "S3-P2", "temperature", "限制屏顶，比较沿程温升"),
    ("两端受限", "S2-P3", "combined", "屏顶和屏底同步收紧"),
    ("中部受限", "S3-P4", "flow", "检查屏中部集中光斑"),
]
CONDITIONS = [
    ("晴空稳态", "clear", "constant", "检查基准镜单和初始余量"),
    ("恒流短云", "short", "constant", "短时遮挡是否需要调镜"),
    ("慢泵云散", "break", "slow", "光照恢复快于泵提速"),
    ("局部云遮", "local", "normal", "对照两路出口温度"),
    ("大范围云遮", "wide", "normal", "观察负荷下降和恢复"),
    ("连续碎云", "broken", "fast", "比较多次遮挡与回投"),
]


def options():
    return dict(levels=BOOK["severity"], labels=BOOK["labels"], profiles=BOOK["profiles"],
                modifiers=MODIFIERS, panels=ALL, paths=SERIES_PATHS, domain=BOOK["thermal"],
                examples=[dict(title=t, scenario=s, modifier=m, note=n) for t, s, m, n in PROFILES],
                conditions=[dict(title=t, weather=w, pump=p, note=n) for t, w, p, n in CONDITIONS],
                weather={k: v for k, v in WEATHER.items() if k != "custom"}, pumps=PUMPS,
                notice=BOOK["notice"], version=BOOK["version"])


def settings(cfg):
    return {k: cfg[k] for k in FIELDS}


def checked(data):
    if not isinstance(data, dict) or set(data) != set(FIELDS):
        raise ValueError("请完整指定模拟 AFD 的档位、曲线、作用屏、背景和温流修正")
    if (any(type(data[k]) not in (int, float) for k in ("beta", "a", "b"))
            or data["modifier"] not in MODES):
        raise ValueError("请检查形状幅度和温流修正参数")
    if not isinstance(data["scope"], (list, str)):
        raise ValueError("请选择有效的作用管屏")
    cfg, sc = normalize(data)
    cfg["scope"] = "all_panels" if sc.panels == ALL else (
        sc.panels[0] if len(sc.panels) == 1 else list(sc.panels))
    return settings(cfg)


def preview(request):
    from ..hami_v4.batch import preview as curve_preview

    if (not isinstance(request, dict) or set(request) - {"cfg", "panel", "u", "state"}
            or not {"cfg", "panel", "u"} <= set(request)):
        raise ValueError("请指定曲线、预览管屏和相对高度")
    cfg = checked(request["cfg"])
    if request["panel"] not in ALL or type(request["u"]) not in (int, float):
        raise ValueError("请检查预览管屏和高度")
    state = request.get("state")
    if state is not None and (not isinstance(state, dict) or set(state) != {"temperature", "flow"}
                              or any(type(x) not in (float, int) or not np.isfinite(x) for x in state.values())):
        raise ValueError("请同时指定有效的管屏均温和分路流量")
    return clean(curve_preview(dict(request, cfg=cfg)))


def panel_states(row, paths):
    """Return the inlet/outlet mean for the actual upstream screen, never a train outlet proxy."""
    if not row.get("valid") or {key: tuple(route) for key, route in paths.items()} != SERIES_PATHS:
        return {}
    temp = np.asarray(row["temp"], dtype=float)
    flow = np.asarray(row["flow"], dtype=float)
    if temp.shape != (2, 8) or flow.shape != (2,) or not np.isfinite(temp).all() or not np.isfinite(flow).all():
        return {}
    avg = means(temp)
    return {p: dict(temperature=float(avg[ALL.index(p)]), flow=float(flow[i]))
            for i, name in enumerate(("A", "B")) for p in paths[name]}


def trial_settings(request, source):
    if not isinstance(request, dict) or set(request) != {"case", "sha", "cfg", "weather", "pump", "dni", "flow"}:
        raise ValueError("请指定来源归档、AFD、天气、泵响应、DNI 和初始流量")
    if request["sha"] != source.signature:
        raise ValueError("来源归档摘要已变化，请重新打开案例")
    if (request["weather"] not in tuple(k for k in WEATHER if k != "custom")
            or request["pump"] not in tuple(PUMPS)):
        raise ValueError("请选择标准天气和泵响应")
    if (type(request["dni"]) not in (int, float) or not isinstance(request["flow"], list)
            or len(request["flow"]) != 2 or any(type(v) not in (int, float) for v in request["flow"])):
        raise ValueError("请填写晴空 DNI 与两路初始流量")
    base = source.data["cfg"]
    cfg = dict(base, **checked(request["cfg"]), optics="joint-rect/1", source="synthetic", csv="", initial="steady",
               weather=request["weather"], pump=request["pump"], dni=request["dni"],
               flow=request["flow"], dispatch="E1", mode="dual")
    return normalize(cfg)[0]


def run_path(root, identifier):
    if root is None or not isinstance(identifier, str) or not TRIAL.fullmatch(identifier):
        raise ValueError("试算编号无效")
    return Path(root) / identifier / "runs" / identifier


def record(root, identifier):
    """Expose only completed, explicitly published simulation jobs."""
    folder = run_path(root, identifier)
    row = read(folder.parent.parent / "status.json")
    if row["id"] != identifier or row["state"] != "complete" or not (folder / "manifest.json").is_file():
        raise ValueError("试算尚未完成归档")
    return row


def title(cfg):
    return f'{cfg["scenario"]} · {WEATHER[cfg["weather"]]} / {PUMPS[cfg["pump"]]}'


def lesson(model, parent):
    """Build an explanation from this run's events, including zero-action and failed branches."""
    data = model.data
    cfg, branches = data["cfg"], data["branches"]
    aps, hold = branches["aps"]["summary"], branches["hold"]["summary"]
    steps = []

    def add(t, name, body, stats, learn, branch="aps", tag=None):
        steps.append(dict(tag=tag or f"{t:g} s", title=name, body=body, stats=stats,
                          learn=learn, play=dict(time=t, branch=branch)))

    add(data["start"], "从重算的晴空镜单开始", "三条策略使用同一次静态求解结果和相同的初始温流条件。",
        [["限值", cfg["scenario"] + " · " + MODIFIERS[cfg["modifier"]]],
         ["晴空 DNI", f'{cfg["dni"]:g} W/m²'], ["起始在投", f'{data["controls"]["0"]["count"]:,} 面']],
        "限值作用屏可以跨越两路。动态动作候选限 E1，复核覆盖全部 16 屏。", tag="起点")
    for evt in branches["aps"]["commands"]:
        what = "、".join(f"{name} {evt[k]} 面" for k, name in (
            ("removed", "撤出"), ("added", "回投"), ("aimed", "改瞄")) if evt.get(k)) or "切换镜单"
        add(evt["request"], "提出" + what, evt["reason"],
            [["请求", f'{evt["request"]:g} s'], ["预计生效", f'{evt["effective"]:g} s']],
            "镜位在生效前仍按上一张镜单计算。")
        if evt["effective"] <= data["end"]:
            add(evt["effective"], what + "生效", "查看镜单切换前后同格 FD 和复核余量的变化。",
                [["模拟生效", f'{evt["effective"]:g} s'], ["模拟回执", f'{evt["ack"]:g} s'],
                 ["当前在投", f'{data["controls"][str(evt["action"])]["count"]:,} 面']],
                "此处为延迟后的端点切换，没有逐镜现场回执或运动轨迹验证。")
    light = model.unit.mean(axis=1)

    def transmission(f):
        return float(np.interp(f["phase"], model.knots, light))

    darkest = min(branches["aps"]["frames"], key=transmission)
    if not branches["aps"]["commands"]:
        add(darkest["t"], "全程未调镜", "本次模拟没有产生动态调镜请求。",
            [["全过程复核", "通过" if aps["passed"] else "未通过"],
             ["最低镜场平均 DNI", f'{cfg["dni"] * transmission(darkest):.1f} W/m²']],
            "零动作仍需核对全屏热流、两路盐温与热状态有效性。", tag="零动作")
    elif transmission(darkest) < 1 - 1.e-6:
        add(darkest["t"], "全场镜位平均 DNI 最低", "展开地面 DNI 分布，查看云影主要影响的扇区。",
            [["镜位平均 DNI", f'{cfg["dni"] * transmission(darkest):.1f} W/m²'],
             ["晴空 DNI", f'{cfg["dni"]:g} W/m²']],
            "切换策略可比较同刻镜单和热流。地面辐照由天气决定，撤镜不改变云影。", tag="云影")
    if hold.get("first") is not None:
        t = hold["first"]
        clock = model.clocks["hold"]
        at = float(clock[min(len(clock)-1, int(np.searchsorted(clock, t)))])
        add(at, "保持原镜单的首次越线", "定位到首次越线时刻对应或紧随其后的归档帧。",
            [["插值越线时刻", f"{t:.3f} s"], ["当前归档帧", f"{at:g} s"]],
            "这是保持原镜单的对照后果，动态 APS 分支需单独复核。", "hold")
    side = "a" if hold["peak_a"] >= hold["peak_b"] else "b"
    add(hold[f"peak_{side}_s"], "保持原镜单的出口峰温", "对照动作前后的热流与下游温度响应。",
        [["最高出口", f'{side.upper()} 路 {hold[f"peak_{side}"]:.3f} ℃'], ["模拟筛查线", "565 ℃"]],
        "沿串联管屏传递的热量可能使峰温滞后于光照恢复。", "hold", tag="原单峰温")
    steps.sort(key=lambda x: x["play"]["time"])
    baseline = branches["conservative"]["summary"]
    stats = [[label, "通过" if row["passed"] else "未通过"] for label, row in
             (("保持原镜单", hold), ("模拟保守", baseline), ("动态 APS", aps))]
    if aps["passed"] and baseline["passed"]:
        stats.extend([["最低在投差", f'{aps["min_online"] - baseline["min_online"]:+,} 面'],
                      ["吸收热量差", f'{aps["energy"] - baseline["energy"]:+.4f} MWh(th)']])
    add(data["end"], "全过程复核", "差值按动态 APS 减模拟保守预撤计算。", stats,
        "仅在两种策略都通过全过程复核时比较收益。", tag="全程")
    return dict(id=data["id"], run=data["id"], title=title(cfg), type="独立试算",
                question="更换限值和运行工况后，需要调整哪些镜子？", steps=steps,
                citation="V4 求解器 · V5 独立试算", source="来源案例 " + parent,
                takeaway="重算静态镜单和 E1 动态策略，原始案例未改动。所有数值均为模拟结果。")
