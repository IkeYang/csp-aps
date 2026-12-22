"""Graphical interface (Streamlit). Start with ``cspaps gui [CASE.yaml]``.

Single-state APS, cloud replay and verification for imported cases.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import gzip
import hashlib
import importlib.machinery
import json
import os
import sys
import threading
import time as _time
import traceback
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import yaml

from cspaps import workflows as wf
from cspaps.config import _SECTIONS, case_from_dict, load_case
from cspaps.field import build_field
from cspaps.clouds import DNI_DEFINITION
from cspaps.gui_plots import (
    aim_scene_3d, dni_points_preview, site_preview, field_dni_map, field_map, flux_diff_map, loss_waterfall,
    pareto_chart, plant_scene, receiver_aims_3d, receiver_aims_map, receiver_map, refinement_chart,
    replay_timeline, state_bars, _viewport,
)
from cspaps.tables import read_user_csv, safe_filename
from cspaps.optics import footprints_at
from cspaps.resources import demo_case_path
from cspaps.receiver import build_grid, incident_limit_w_m2, panel_of, surface_normal, surface_point
from cspaps.simulate import STAGES, evaluate, sun_state

# Streamlit executes this file as a fresh module named "__main__" on every rerun, with ``__file__`` set but no
# ``__spec__``. Worker processes of the background jobs' process pools (``parallel.pool``: ``spawn`` on Windows,
# ``forkserver`` on Linux) re-execute such a main *file*: the whole GUI would run once per worker without a Streamlit
# session, logging "Thread 'MainThread': missing ScriptRunContext!" for every st.* call and delaying each worker.
# Workers only receive cspaps functions and data, never anything defined here, so a main spec named "__main__" tells
# multiprocessing to leave the main module alone in the children (``multiprocessing.spawn._fixup_main_from_name``).
if __name__ == "__main__" and getattr(sys.modules.get("__main__"), "__spec__", None) is None:
    sys.modules["__main__"].__spec__ = importlib.machinery.ModuleSpec("__main__", None)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CASE = demo_case_path()  # repository copy, or the copy packaged in the wheel
RESULTS = Path.cwd() / "results" / "gui"
UPLOADS = RESULTS / "_uploads"

PAGES = ["总览", "瞄准优化", "云影回放", "光学校验", "参数设置", "运行记录", "方法与理论"]
PAGE_LABELS = {"总览": "◎  总览", "瞄准优化": "◉  静态瞄准 · APS",
               "云影回放": "☁  动态调度 · 云影回放", "光学校验": "◇  光学校验", "参数设置": "⚙  参数设置",
               "运行记录": "☰  运行记录", "方法与理论": "∑  方法与理论"}
PLOTLY_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}
# Blocking input problems found while drawing the current page (the script reruns from the top on every
# interaction, so this list is fresh each time); any entry disables the run buttons.
INPUT_ERRORS: list[str] = []
_CHART_ARCHIVE_RUN_DIR: Path | None = None
_CHART_ARCHIVE_LOCK = threading.Lock()

SECTION_TITLES = {
    "site": "站址", "receiver": "集热器与管屏", "heliostat": "定日镜", "sun": "太阳", "atmosphere": "大气衰减",
    "weather": "气象数据", "shading": "阴影与遮挡", "field": "镜场", "aps": "瞄准策略 APS",
    "uniformity": "吸热器均匀受热", "engine": "在线控制引擎", "realtime": "回放（云影）",
    "mcrt": "蒙特卡洛光线追迹校验",
}
LABELS = {
    "site.latitude": "纬度 (°，北为正)", "site.longitude": "经度 (°，东为正)", "site.elevation_m": "海拔 (m)",
    "site.timezone": "时区",
    "receiver.center": "中心点 [x, y, z] (m)", "receiver.diameter": "直径 (m)", "receiver.height": "高度 (m)",
    "receiver.max_flux_kw_m2": "默认 AFD (kW/m²)", "receiver.n_azimuth": "周向网格数",
    "receiver.n_height": "高度网格数", "receiver.tower_diameter": "塔身直径 (m，空 = 同集热器，0 = 不算塔影)",
    "receiver.tower_height": "塔高：塔顶离地 (m，空 = 吸热器底部)",
    "receiver.absorptivity": "吸收率", "receiver.flux_limit_basis": "限值口径 (incident 入射 / absorbed 吸收)",
    "receiver.n_panels": "管屏数", "receiver.panel_start_azimuth_deg": "1 号管屏起始方位 (°)",
    "receiver.panel_max_flux_kw_m2": "各管屏允许通量 (YAML 列表，kW/m²)",
    "receiver.panel_absorptivity": "各管屏吸收率 (YAML 列表)",
    "receiver.panel_flux_bias": "各管屏 实测/模型 通量比 (反馈，YAML 列表)",
    "receiver.limit_height_profile": "允许通量的高度分布系数 (由下至上，YAML 列表)",
    "heliostat.width": "宽 (m)", "heliostat.height": "高 (m)", "heliostat.pivot_height": "旋转中心高度 (m)",
    "heliostat.reflectivity": "反射率", "heliostat.cleanliness": "清洁度",
    "heliostat.slope_error_mrad": "斜率误差 (mrad)", "heliostat.tracking_error_mrad": "跟踪误差 (mrad)",
    "heliostat.specular_error_mrad": "镜面散射误差 (mrad)",
    "heliostat.focusing": "聚焦方式 (slant_range / flat / 焦距 m)",
    "sun.shape": "太阳形状", "sun.sigma_mrad": "高斯 σ (mrad)", "sun.half_angle_mrad": "圆盘半角 (mrad)",
    "sun.dni_model": "晴空 DNI 模型", "sun.dni_constant_w_m2": "常数 DNI (W/m²)",
    "atmosphere.model": "衰减模型", "atmosphere.extinction_per_km": "消光系数 (1/km)",
    "weather.source": "来源", "weather.file": "文件路径 (EPW / CSV)",
    "shading.enabled": "计算阴影遮挡", "shading.n_points": "每边采样点数", "shading.tower_shadow": "计算塔影",
    "field.layout_file": "镜场坐标 CSV（优先于生成器）", "field.generator": "布置生成器参数 (YAML)",
    "field.boundary": "场地边界多边形 (YAML)", "field.exclusion_radius": "塔周禁排半径 (m)",
    "aps.method": "求解方法", "aps.safety_margin": "安全裕度", "aps.n_height_levels": "候选高度数",
    "aps.height_span": "候选高度覆盖比例", "aps.azimuth_offsets_deg": "候选周向偏移 (°)",
    "aps.passes": "改进轮数", "aps.tie_tolerance": "等效功率容差",
    "aps.move_penalty_per_m": "移动代价（每移动 1 m 须多换来的该镜功率比例）",
    "aps.initial_aim": "初始瞄准方案（没有运行状态时）", "aps.max_aim_shift_m": "瞄准点最大移动 (m，0 = 不限)",
    "aps.max_rotation_deg": "镜面最大转角 (°，0 = 不限)",
    "aps.allow_defocus": "允许散焦", "aps.milp_time_limit_s": "MILP 时限 (s)", "aps.milp_max_nnz": "MILP 系数上限", "aps.verify": "细网格复核",
    "aps.verify_max_rounds": "热点约束最多轮数", "aps.verify_max_cells": "复核网格上限",
    "aps.auto_grid": "自动细化求解网格", "aps.max_solver_cells": "求解网格上限",
    "aps.certify": "计算最优性证书（上界与差距）", "aps.certify_time_s": "证书迭代时限 (s)",
    "aps.subfield_sectors": "子场分解扇区数",
    "aps.certify_rounds": "松弛随机取整次数",     "uniformity.enabled": "启用均匀度约束", "uniformity.max_cv": "允许二维 CV (ε)",
    "uniformity.mode": "均匀度目标模式", "uniformity.weight": "均匀度权重 λ",
    "uniformity.panels": "考核管屏 H (YAML 列表，空 = 全部)", "uniformity.z_range": "考核高度范围 [z1, z2]",
    "uniformity.min_load_mw": "考核区最低吸收功率 (MW)", "uniformity.mu_iters": "权重二分次数",
    "uniformity.passes": "局部搜索轮数",
    "engine.period_s": "控制周期 (s)", "engine.command_latency_s": "指令延迟 (s)",
    "engine.max_dni_age_s": "DNI 最大数据年龄 (s)", "engine.forecast_margin": "预报裕度",
    "engine.no_forecast_policy": "无预报时的约束 DNI", "engine.stale_policy": "数据过期时的约束 DNI",
    "engine.response_refresh_deg": "光斑缓存刷新角 (°)", "engine.reshade_below_elevation_deg": "复核重算遮挡的高度角上限 (°)",
    "engine.max_slew_deg_s": "镜面转速 (°/s，0 = 不限)", "engine.timeout_s": "求解时限 (s)",
    "engine.priority_dni_change": "优先重算的 DNI 变化比例", "engine.fallback": "复核失败时的回退策略",
    "realtime.start": "开始时间", "realtime.duration_min": "时长 (min)", "realtime.step_s": "控制周期 (s)",
    "realtime.substep_s": "云影动画与复核间隔 (s，0 = 只在控制时刻)",
    "realtime.forecast_horizon_s": "预报时长 (s)", "realtime.forecast_step_s": "预报快照间隔 (s)",
    "realtime.clouds": "云列表 (YAML)", "realtime.random_clouds": "随机云设置 (YAML)",
    "realtime.scenario": "场景", "realtime.dni_delay_s": "DNI 数据延迟 (s)", "realtime.dni_dropout_s": "DNI 丢失时段 [起, 止] (s)",
    "realtime.strategies": "对比策略 (YAML)",
    "aps.coupled_exact_limit": "联合姿态穷举规模上限", "aps.coupled_trials": "联合姿态局部搜索次数",
    "mcrt.rays_per_heliostat": "每面镜子光线数", "mcrt.seed": "随机种子", "mcrt.n_seeds": "重复次数（种子数）",
    "mcrt.tracking_mode": "跟踪误差 (per_ray 统计 / per_heliostat 逐镜偏置)",
}
CHOICES = {
    "sun.shape": ["gaussian", "pillbox"], "sun.dni_model": ["meinel", "constant"],
    "atmosphere.model": ["vittitoe_biggs_clear", "vittitoe_biggs_hazy", "beer_lambert"],
    "weather.source": ["clear_sky", "file"], "aps.method": ["greedy", "kfactor", "center", "milp", "subfield"],
    "aps.initial_aim": ["spread", "center", "none", "kfactor"],
    "uniformity.mode": ["cv_limit", "weighted"],
    "receiver.flux_limit_basis": ["incident", "absorbed"],
    "engine.no_forecast_policy": ["clear_sky", "current"], "engine.stale_policy": ["clear_sky", "last"],
    "engine.fallback": ["hold_or_defocus", "defocus", "none"],
    "realtime.scenario": ["clouds", "moving_edge", "sudden_clear"],
    "mcrt.tracking_mode": ["per_ray", "per_heliostat"],
}
CHOICE_LABELS = {
    "aps.initial_aim": {"spread": "均布瞄准（推荐）", "center": "全部瞄中心", "none": "不设初始状态（纯功率）",
                        "kfactor": "瞄准因子（上下两条带）"},
    "sun.shape": {"gaussian": "高斯太阳盘", "pillbox": "均匀圆盘"},
    "sun.dni_model": {"meinel": "Meinel 晴空模型", "constant": "固定 DNI"},
    "atmosphere.model": {"vittitoe_biggs_clear": "清澈大气", "vittitoe_biggs_hazy": "霾天大气",
                         "beer_lambert": "Beer–Lambert 消光"},
    "weather.source": {"clear_sky": "晴空模型", "file": "EPW / DNI 文件"},
    "aps.method": {"greedy": "贪心 APS（推荐）", "kfactor": "瞄准因子法", "center": "中心瞄准基准",
                   "milp": "混合整数精确法（小镜场）", "subfield": "子场分解（可并行）"},
    "uniformity.mode": {"cv_limit": "CV 上限约束", "weighted": "固定权重折中"},
    "realtime.scenario": {"clouds": "随机云影", "moving_edge": "移动云边", "sudden_clear": "云层突然移开"},
    "engine.no_forecast_policy": {"clear_sky": "晴空 DNI 保守约束", "current": "使用当前 DNI"},
    "engine.stale_policy": {"clear_sky": "晴空 DNI 保守约束", "last": "沿用最近有效数据"},
    "engine.fallback": {"hold_or_defocus": "保持安全旧方案，否则散焦", "defocus": "散焦超限贡献镜", "none": "不自动回退"},
    "receiver.flux_limit_basis": {"incident": "按入射热流限制", "absorbed": "按吸收热流限制"},
    "mcrt.tracking_mode": {"per_ray": "每条光线随机误差", "per_heliostat": "每面镜固定偏差"},
}
HELP = {
    "site.latitude": "场址纬度，北纬为正。用于计算太阳高度角和方位角。",
    "site.longitude": "场址经度，东经为正。当地时间按算例时区解释。",
    "receiver.center": "圆柱吸热器中心的三维坐标 [东向 x, 北向 y, 高度 z]，单位米。",
    "receiver.max_flux_kw_m2": "吸热器表面局部入射热流上限。超限会触发重分配、散焦或不可执行状态。",
    "receiver.panel_absorptivity": "每个管屏把入射热流转成吸收热流的比例。未填写时使用整台吸热器的吸收率。",
    "weather.file": "EPW 文件或两列 CSV（time,dni）。DNI 单位 W/m²，时间需注明时区或按场址时区解释。",
    "aps.method": "瞄准算法为每面镜子选择接收器表面的位置。贪心法适合大镜场，小规模 MILP 可作候选集精确基准。",
    "aps.safety_margin": "相对设备通量上限预留的比例。例如 0.05 表示优化目标不超过上限的 95%。",
    "aps.initial_aim": "没有上传运行方案时，计算从这个初始瞄准出发，镜子离开它要付移动代价。瞄哪个高度都差不多的镜子会留在"
                       "初始方案给的位置，所以它决定 λ = 0 时热流的样子：均布瞄准铺满高度、峰值最低；全部瞄中心热斑在中部、"
                       "峰值用到上限；不设初始状态功率最高、热流集中在单镜效率最好的高度。三者功率一般相差不到 1%。",
    "aps.move_penalty_per_m": "一面镜的瞄准点每离开初始状态 1 m，至少要多换来这个比例的该镜功率才值得移动。0.001 = 每米 0.1%，"
                              "移动 15 m 要多 1.5%。0 = 移动不计代价（λ = 0 时会全部移到单镜功率最大的位置）。",
    "aps.max_aim_shift_m": "硬约束：相对初始状态，瞄准点在吸热器表面最多移动这么远（米）。0 = 不限。",
    "aps.max_rotation_deg": "硬约束：相对初始状态，镜面法向最多转这么多度（同一太阳位置下两个瞄准点对应的镜面姿态之差）。0 = 不限。",
    "uniformity.mode": "CV 上限模式直接要求二维 CV 不超过目标。固定权重模式最大化吸收功率 − λ × 考核区面积 × 热流标准差。",
    "uniformity.max_cv": "考核区面积加权二维变异系数上限。CV 越小表示表面热流越均匀。",
    "uniformity.weight": "固定权重 λ。数值越大越重视均匀受热，可能牺牲部分吸收功率。",
    "uniformity.panels": "参与均匀度统计和优化的管屏编号，从 1 开始。留空表示整个圆柱表面。",
    "uniformity.z_range": "考核区域高度 [最低 z, 最高 z]，单位米。留空表示吸热器全高。",
    "uniformity.min_load_mw": "考核区域最低吸收功率。未达到时该运行状态按不满足目标处理。",
    "engine.max_slew_deg_s": "镜面法向最大转速，用于排除本控制周期内物理上来不及到达的瞄准点。",
    "realtime.step_s": "在线引擎每隔这么久算一次新方案；新方案下一个控制时刻才生效（一个周期的延迟）。",
    "realtime.substep_s": "两个控制时刻之间，方案保持不变而云在移动：每隔这么久按真实 DNI 重新计算一次热流并在细网格上复核，云散、云来的瞬间不会被漏掉，动画也更连贯。间隔越小越准、越慢；0 = 只在控制时刻计算。",
    "field.generator": "径向交错或仿生螺旋镜场生成参数。在指定范围内生成用于 APS 试算的镜位。",
    "field.boundary": "场地多边形顶点按 x 东向、y 北向填写米制坐标，例如 [[-420,-300],[420,-300],[420,480],[-420,480]]。",
    "aps.certify": "用拉格朗日对偶 + Frank–Wolfe 计算任何方案都不可能超过的目标值上界，并用松弛解引导取整改进方案。",
    "aps.certify_rounds": "对松弛解做随机取整的次数；每次取整后修复通量并局部搜索，保留最好的方案。",
    "heliostat.width": "定日镜反射面宽度（水平方向），单位米。", "heliostat.height": "定日镜反射面高度，单位米。",
    "heliostat.pivot_height": "定日镜旋转中心离地高度，单位米。",
    "receiver.diameter": "圆柱外置式吸热器直径，单位米。", "receiver.height": "吸热器受光段高度，单位米。",
    "receiver.tower_height": "塔影按塔身（塔身直径，地面到塔顶）加吸热器（吸热器直径，吸热器底到顶）两段圆柱计算。"
                             "塔顶默认就是吸热器底部；塔身高出吸热器或吸热器下有平台时在这里填写。",
    "receiver.tower_diameter": "塔身直径用于计算塔影；不填与吸热器相同，填 0 不计塔影。",
    "field.exclusion_radius": "塔周不允许布置定日镜的半径（检修通道、塔基础等），单位米。",
    "aps.n_height_levels": "每面镜在吸热器高度方向的候选瞄准层数。层数越多越接近连续瞄准，计算越慢。",
    "aps.azimuth_offsets_deg": "候选瞄准点相对正对方位的周向偏移（度），YAML 列表，例如 [-6, 0, 6]。",
}
STATE_ZH = {"ready": "仿真计划通过复核", "fallback": "使用保守回退方案", "infeasible": "无可行运行方案",
            "pending": "待计算", "awaiting_confirmation": "待人工确认", "confirmed": "已记录人工确认", "n/a": "—",
            "ok": "通过复核", "margin_reduced": "设备限值内，安全裕度不足", "unverified": "待复核",
            "uniformity_infeasible": "均匀度或最低负荷未达标"}
UNIFORMITY_ZH = {"weighted": "按权重折中", "feasible": "CV 达标", "not_reached": "CV 超出目标",
                 "below_min_load": "低于最低负荷", "disabled": "未启用", "not_checked": "未考核"}
STRAT_ZH = {"center": "中心瞄准基准", "aps_reactive": "APS · 当前 DNI", "aps_predictive": "APS · 含 DNI 预测"}


# --------------------------------------------------------------------------- state & helpers

def _initial_case_path() -> Path:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default=None)
    args, _ = parser.parse_known_args(sys.argv[1:])
    return Path(args.case) if args.case else DEFAULT_CASE


def _load_into_state(data: dict, base_dir: Path, source: dict | None = None) -> None:
    """Make ``data`` the current case; ``base_dir`` = the folder its relative file paths are read from.

    ``source`` says where it came from ({"kind": "demo" | "folder" | "upload" | "run", "path": ...}); the "演示数据"
    mark and the data note follow it, so loading another case always clears them (default: keep the current
    source, e.g. for an edited YAML)."""
    src = source or st.session_state.get("case_source") or {"kind": "folder", "path": str(base_dir)}
    st.session_state["case_source"] = src
    st.session_state["demo_data"] = src.get("kind") == "demo"
    st.session_state["case_dict"] = data
    st.session_state["base_dir"] = str(base_dir)
    site, weather = data.get("site") or {}, data.get("weather") or {}
    st.session_state["weather_site"] = (site.get("latitude"), site.get("longitude"), weather.get("file"))
    st.session_state["ver"] = st.session_state.get("ver", 0) + 1
    for k in [k for k in st.session_state if k.startswith("res_") or k.startswith("job_")]:
        del st.session_state[k]


def _case():
    try:
        return case_from_dict(st.session_state["case_dict"], base_dir=st.session_state["base_dir"]), None
    except Exception as exc:  # noqa: BLE001 - show any validation problem to the user
        return None, str(exc)


def _save_upload(upload) -> Path:
    content = upload.getvalue()
    directory = UPLOADS / hashlib.sha256(content).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / Path(upload.name).name
    if not path.exists():
        path.write_bytes(content)
    return path


def _widget(section: str, name: str, value, key: str):
    full = f"{section}.{name}"
    label = LABELS.get(full, name)
    help_text = HELP.get(full)
    if full in CHOICES:
        opts = CHOICES[full]
        idx = opts.index(value) if value in opts else 0
        fmt = CHOICE_LABELS.get(full)
        if fmt:
            return st.selectbox(label, opts, index=idx, key=key, format_func=lambda item: fmt.get(item, item), help=help_text)
        return st.selectbox(label, opts, index=idx, key=key, help=help_text)
    if isinstance(value, bool):
        return st.checkbox(label, value=value, key=key, help=help_text)
    if isinstance(value, int):
        return int(st.number_input(label, value=value, step=1, key=key, help=help_text))
    if isinstance(value, float):
        return float(st.number_input(label, value=value, format="%g", key=key, help=help_text))
    if isinstance(value, str):
        return st.text_input(label, value=value, key=key, help=help_text)
    text = st.text_area(label, value=yaml.safe_dump(value, allow_unicode=True, default_flow_style=None).strip()
                        if value is not None else "", key=key, height=100 if isinstance(value, (dict, list)) else 68,
                        help=help_text or "高级复合参数，使用 YAML 格式。留空表示采用默认值。")
    return yaml.safe_load(text) if text.strip() else None


_DEFAULTS = None


def _defaults():
    global _DEFAULTS
    if _DEFAULTS is None:
        _DEFAULTS = case_from_dict({"site": {"latitude": 0, "longitude": 0},
                                    "receiver": {"center": [0, 0, 1], "diameter": 1, "height": 1},
                                    "heliostat": {"width": 1, "height": 1, "pivot_height": 1}})
    return _DEFAULTS


def _fields(section: str, fields: list[str] | None = None, n_cols: int = 2) -> None:
    """Widgets of some fields of a case section, written back to the case dict."""
    data = st.session_state["case_dict"]
    ver = st.session_state["ver"]
    cls = _SECTIONS[section]
    current = dict(data.get(section) or {})
    default_obj = dataclasses.asdict(getattr(_defaults(), section))
    cols = st.columns(n_cols)
    new = dict(current)
    names = [f.name for f in dataclasses.fields(cls) if fields is None or f.name in fields]
    if fields is not None:
        names = [n for n in fields if n in names]
    for i, name in enumerate(names):
        value = current.get(name, default_obj.get(name))
        if isinstance(value, tuple):
            value = list(value)
        if isinstance(default_obj.get(name), float) and isinstance(value, int) and not isinstance(value, bool):
            value = float(value)
        with cols[i % n_cols]:
            try:
                new[name] = _widget(section, name, value, f"{ver}:{section}.{name}")
            except yaml.YAMLError as exc:
                st.error(f"{name}: YAML 格式错误 {exc}")
                INPUT_ERRORS.append(f"{LABELS.get(f'{section}.{name}', name)} 的 YAML 格式错误")
    data[section] = {k: v for k, v in new.items() if k in current or v != default_obj.get(k)}


def _section_form(section: str, expanded: bool = False, fields: list[str] | None = None,
                  title: str | None = None) -> None:
    with st.expander(title or SECTION_TITLES.get(section, section), expanded=expanded):
        _fields(section, fields)


def _show_files(result: dict, images: list[str] | None = None) -> None:
    files = result["files"]
    for label in images if images is not None else [k for k in files if str(files[k]).endswith(".png")]:
        if label in files and Path(files[label]).exists():
            st.image(str(files[label]), width="stretch")
    with st.expander("结果数据 (JSON)"):
        st.json(result["summary"])
    download_labels = {"aims_csv": "逐镜瞄准方案 CSV", "flux_png": "吸热器热流图", "summary_json": "计算摘要 JSON",
                       "efficiency_png": "镜场效率图", "layout_csv": "优化镜位 CSV", "history_csv": "搜索历史 CSV",
                       "ranking_csv": "候选排名 CSV", "case_yaml": "算例参数 YAML", "bound_csv": "上界收敛记录 CSV",
                       "curve_csv": "权衡曲线 CSV", "potential_npz": "场地潜力图 NPZ"}
    cols = st.columns(4)
    for i, (label, path) in enumerate(files.items()):
        path = Path(path)
        if path.exists() and path.is_file():
            with cols[i % 4]:
                st.download_button(f"下载 {download_labels.get(label, path.name)}", path.read_bytes(), file_name=path.name,
                                   key=f"dl:{st.session_state['ver']}:{path}")
    if result.get("run_dir"):
        st.caption(f"运行记录：{result['run_dir']}")


# --------------------------------------------------------------------------- visual building blocks

def _apply_theme() -> None:
    st.markdown("""<style>
:root{--cs-navy:#0f2a3a;--cs-teal:#14806f;--cs-teal-d:#0e5e52;--cs-amber:#e09b2d;--cs-ink:#16232b;
      --cs-muted:#5d6d74;--cs-line:#dfe6e6;--cs-bg:#f2f6f8;--cs-cyan:#22c7d8;--cs-deep:#08131d;
      --cs-mono:'JetBrains Mono','SFMono-Regular','Cascadia Mono',Consolas,'Roboto Mono',monospace}
.stApp{font-family:Inter,'Noto Sans SC','PingFang SC','Microsoft YaHei',sans-serif;
  background:radial-gradient(1100px 520px at 88% -8%,#d9f1f4 0%,transparent 60%),
    radial-gradient(900px 480px at -6% 4%,#e6eefc 0%,transparent 55%),
    linear-gradient(rgba(15,42,58,.035) 1px,transparent 1px) 0 0/28px 28px,
    linear-gradient(90deg,rgba(15,42,58,.035) 1px,transparent 1px) 0 0/28px 28px,var(--cs-bg)}
.stMainBlockContainer{padding-top:2.4rem;max-width:1520px}
header[data-testid="stHeader"]{background:transparent}
[data-testid="stDeployButton"],[data-testid="stAppDeployButton"],#MainMenu,footer{display:none!important}
section[data-testid="stSidebar"]{background:linear-gradient(185deg,#06121b 0%,#0b2431 48%,#0f3a40 100%);
  border-right:1px solid #22c7d822}
section[data-testid="stSidebar"] p,section[data-testid="stSidebar"] span,section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] div[data-testid="stCaptionContainer"]{color:#dce9e7}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]{background:#ffffff12;border-color:#ffffff40}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] *{color:#dce9e7!important}
section[data-testid="stSidebar"] .stButton>button,section[data-testid="stSidebar"] .stDownloadButton>button{
  background:#ffffff14;border:1px solid #ffffff38;color:#e8f1ef;width:100%}
section[data-testid="stSidebar"] .stButton>button:hover,section[data-testid="stSidebar"] .stDownloadButton>button:hover{
  background:#ffffff26;border-color:#ffffff66;color:#fff}
section[data-testid="stSidebar"] [role="radiogroup"]{gap:.15rem}
section[data-testid="stSidebar"] [role="radiogroup"] label{padding:.5rem .7rem;border-radius:9px;width:100%}
section[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:#ffffff14}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:#ffffff22;box-shadow:inset 3px 0 0 var(--cs-amber)}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p{color:#fff;font-weight:650}
section[data-testid="stSidebar"] [data-testid="stRadioOption"]>div>div:first-child{display:none}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button{background:#ffffff1a;border-color:#ffffff55}
div[class*="st-key-card_"]{position:relative;background:rgba(255,255,255,.94);border-radius:16px;
  border:1px solid #14806f1f!important;box-shadow:0 1px 2px #0f2a3a10,0 8px 24px -14px #0f2a3a40;
  backdrop-filter:blur(6px);transition:box-shadow .2s ease,transform .2s ease}
div[class*="st-key-card_"]:before{content:"";position:absolute;left:18px;right:18px;top:0;height:2px;border-radius:2px;
  background:linear-gradient(90deg,var(--cs-cyan),var(--cs-teal) 45%,var(--cs-amber))}
div[class*="st-key-card_"]:hover{box-shadow:0 1px 2px #0f2a3a10,0 14px 32px -16px #0f2a3a55}
.cs-brand{display:flex;align-items:center;gap:.65rem;margin:.2rem 0 .1rem}
.cs-brand .name{font:750 1.32rem Inter,sans-serif;letter-spacing:.04em;color:#fff}
.cs-brand .sub{font-size:.72rem;color:#9fc0bb;letter-spacing:.08em}
.cs-logo{width:34px;height:34px;border-radius:9px;flex:none;box-shadow:0 0 18px #22c7d855;background:
  radial-gradient(circle at 50% 38%,#ffd38a 0 16%,transparent 18%),
  repeating-radial-gradient(ellipse at 50% 118%,#0b524f 0 4px,#6cc0b1 5px 6px,#124e4c 7px 9px)}
.cs-side-card{background:#ffffff10;border:1px solid #ffffff26;border-radius:10px;padding:.7rem .8rem;margin:.4rem 0;
  font-size:.8rem;color:#dce9e7;line-height:1.55}
.cs-side-card b{color:#fff}
.cs-hero{position:relative;overflow:hidden;border-radius:18px;padding:1.35rem 1.6rem 1.2rem;margin:0 0 1.1rem;color:#fff;
  background:linear-gradient(118deg,#06121b 0%,#0d2f3a 45%,#135a55 100%);box-shadow:0 10px 30px -12px #06121baa;
  border:1px solid #22c7d833}
.cs-hero:before{content:"";position:absolute;inset:0;pointer-events:none;opacity:.55;
  background:linear-gradient(rgba(34,199,216,.08) 1px,transparent 1px) 0 0/22px 22px,
    linear-gradient(90deg,rgba(34,199,216,.08) 1px,transparent 1px) 0 0/22px 22px,
    linear-gradient(100deg,transparent 30%,rgba(255,209,102,.16) 45%,transparent 60%) 0 0/220% 100%;
  animation:cs-sweep 9s linear infinite}
@keyframes cs-sweep{from{background-position:0 0,0 0,120% 0}to{background-position:0 0,0 0,-120% 0}}
.cs-hero:after{content:"";position:absolute;right:-70px;top:-90px;width:280px;height:280px;border-radius:50%;
  background:radial-gradient(circle,#f6c66f 0%,#e09b2d66 30%,transparent 68%)}
.cs-hero .eyebrow{font-size:.74rem;letter-spacing:.14em;color:#a8d4cb;font-weight:650}
.cs-hero .title{font-size:1.7rem;font-weight:760;margin:.15rem 0 .25rem;letter-spacing:.01em}
.cs-hero .desc{font-size:.93rem;color:#d5e7e3;max-width:980px;line-height:1.6}
.cs-chip{display:inline-block;padding:.2rem .65rem;border-radius:999px;background:#ffffff1c;border:1px solid #ffffff33;
  font-size:.76rem;margin:.65rem .4rem 0 0;color:#eef7f5}
.cs-kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(175px,100%),1fr));gap:12px;margin:.2rem 0 1rem}
.cs-kpi{position:relative;overflow:hidden;background:linear-gradient(150deg,#0a1b26 0%,#0f2b36 60%,#123a40 100%);
  border:1px solid #22c7d82e;border-radius:14px;padding:.8rem 1rem .75rem 1.1rem;
  box-shadow:0 8px 22px -14px #06121bcc,inset 0 1px 0 #ffffff12}
.cs-kpi:after{content:"";position:absolute;right:-30px;top:-40px;width:110px;height:110px;border-radius:50%;
  background:radial-gradient(circle,#22c7d826 0%,transparent 70%);pointer-events:none}
.cs-kpi:before{content:"";position:absolute;left:0;top:12px;bottom:12px;width:3px;border-radius:3px;background:var(--cs-cyan);
  box-shadow:0 0 10px var(--cs-cyan)}
.cs-kpi.good:before{background:#2ee6a6;box-shadow:0 0 10px #2ee6a6}.cs-kpi.warn:before{background:#ffb547;box-shadow:0 0 10px #ffb547}
.cs-kpi.bad:before{background:#ff6b5e;box-shadow:0 0 10px #ff6b5e}.cs-kpi.navy:before{background:#7aa7ff;box-shadow:0 0 10px #7aa7ff}
.cs-kpi .k{font-size:.76rem;color:#8fb6c2;letter-spacing:.06em}
.cs-kpi .v{font:700 1.38rem var(--cs-mono);color:#ecfbff;font-variant-numeric:tabular-nums;line-height:1.3;
  margin-top:.14rem;overflow-wrap:anywhere;text-shadow:0 0 14px #22c7d840}
.cs-kpi .u{font:500 .8rem Inter,sans-serif;color:#8fb6c2;margin-left:.22rem}
.cs-kpi .n{font-size:.74rem;color:#9fbcc6;margin-top:.2rem;line-height:1.45}
.cs-sec{display:flex;align-items:center;gap:.55rem;font-weight:680;font-size:1.03rem;color:var(--cs-ink);margin:.05rem 0 .35rem}
.cs-step{display:inline-grid;place-items:center;width:26px;height:26px;border-radius:8px;
  background:linear-gradient(135deg,var(--cs-cyan),var(--cs-teal));box-shadow:0 0 0 3px #22c7d822,0 4px 10px -4px #14806f;
  color:#fff;font:700 .78rem var(--cs-mono);flex:none}
.cs-sec-cap{color:var(--cs-muted);font-size:.84rem;margin:-.1rem 0 .65rem;line-height:1.55}
.cs-callout{border-radius:12px;padding:.85rem 1.1rem;border:1px solid;border-left-width:4px;margin:.3rem 0 1rem;line-height:1.6;
  font-size:.9rem;color:var(--cs-ink);backdrop-filter:blur(4px)}
.cs-callout.ok{background:#eaf6f1;border-color:#a7d8c5}.cs-callout.warn{background:#fdf5e7;border-color:#efcf94}
.cs-callout.bad{background:#fbecea;border-color:#eab2ab}.cs-callout.info{background:#edf3f6;border-color:#c4d7e0}
.cs-callout .t{font-weight:700;margin-bottom:.2rem}
.cs-flow{background:#fff;border:1px solid var(--cs-line);border-radius:14px;padding:1.05rem 1.2rem .9rem;height:100%}
.cs-flow .tag{font-size:.72rem;color:var(--cs-teal);font-weight:700;letter-spacing:.1em}
.cs-flow .h{font-size:1.1rem;font-weight:720;margin:.15rem 0 .35rem;color:var(--cs-ink)}
.cs-flow .p{color:var(--cs-muted);font-size:.86rem;line-height:1.6}
.cs-flow ul{margin:.35rem 0 .2rem 1.05rem;padding:0;color:var(--cs-muted);font-size:.84rem;line-height:1.65}
.cs-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(165px,100%),1fr));gap:10px;margin:.25rem 0 .6rem}
.cs-card{background:#fff;border:1px solid var(--cs-line);border-top:3px solid var(--cs-teal);border-radius:10px;padding:.7rem .95rem}
.cs-k{font-size:.8rem;color:var(--cs-muted)}.cs-v{font-size:1.15rem;font-weight:660;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
div.stButton>button[kind="primary"],div.stDownloadButton>button[kind="primary"]{
  background:linear-gradient(120deg,var(--cs-teal) 0%,#119c91 55%,var(--cs-cyan) 130%);border:0;
  color:#fff;border-radius:10px;font-weight:650;padding:.5rem 1.2rem;box-shadow:0 6px 16px -8px #14806fcc}
div.stButton>button[kind="primary"]:hover{filter:brightness(1.06);box-shadow:0 0 0 3px #22c7d833,0 8px 20px -8px #14806f;color:#fff}
div.stButton>button{border-radius:10px;transition:box-shadow .15s ease,border-color .15s ease}
div.stButton>button:hover{border-color:var(--cs-cyan)}
.stTabs [data-baseweb="tab-list"],.stTabs div:has(> [data-testid="stTab"]){gap:.25rem;background:#e6eef1;border-radius:12px;
  padding:.25rem;border:1px solid #d6e2e6;flex-wrap:wrap;width:fit-content;max-width:100%}
.stTabs [data-baseweb="tab"],.stTabs [data-testid="stTab"]{padding:.38rem .9rem;border-radius:9px;height:auto;
  transition:background .15s ease,box-shadow .15s ease}
.stTabs [data-testid="stTab"]:hover{background:#ffffff99}
.stTabs [aria-selected="true"]{color:var(--cs-teal-d)!important;font-weight:650;background:#fff;
  box-shadow:0 1px 2px #0f2a3a1a,0 0 0 1px #22c7d840}
.stTabs [aria-selected="true"] p{color:var(--cs-teal-d)!important;font-weight:650}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"],.stTabs .react-aria-SelectionIndicator{display:none}
.cs-spec{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(330px,100%),1fr));gap:0;margin:.4rem 0 1rem;
  background:#0b1c27;border:1px solid #22c7d82e;border-radius:14px;overflow:hidden}
.cs-spec .r{display:flex;justify-content:space-between;gap:1rem;padding:.55rem .9rem;background:#0b1c27;color:#9fbcc6;font-size:.82rem;
  box-shadow:inset 0 -1px 0 #22c7d826,inset -1px 0 0 #22c7d826}
.cs-spec .r b{color:#ecfbff;font:600 .82rem var(--cs-mono);text-align:right;overflow-wrap:anywhere}
div[data-testid="stPlotlyChart"]{border-radius:14px;overflow:hidden}
.cs-scores{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(260px,100%),1fr));gap:12px;margin:.3rem 0 .8rem}
.cs-score{background:linear-gradient(150deg,#0a1b26 0%,#0f2b36 60%,#123a40 100%);border:1px solid #22c7d82e;border-radius:14px;
  padding:.75rem 1rem .6rem;box-shadow:0 8px 22px -14px #06121bcc}
.cs-score .h{display:flex;justify-content:space-between;align-items:center;color:#ecfbff;font-weight:700;margin-bottom:.35rem}
.cs-score .h span{font-size:.72rem;padding:.12rem .55rem;border-radius:999px;font-weight:650}
.cs-score.good .h span{background:#2ee6a622;color:#2ee6a6;border:1px solid #2ee6a666}
.cs-score.bad .h span{background:#ff6b5e22;color:#ff8a80;border:1px solid #ff6b5e66}
.cs-score .r{display:flex;justify-content:space-between;gap:.8rem;padding:.22rem 0;border-top:1px solid #22c7d81a;
  font-size:.8rem;color:#9fbcc6}
.cs-score .r b{font:600 .8rem var(--cs-mono);color:#ecfbff}
.cs-score .r b.good{color:#2ee6a6}.cs-score .r b.bad{color:#ff8a80}.cs-score .r b.warn{color:#ffb547}
div[data-testid="stExpander"] details{border-radius:10px;background:#fff}
.katex{font-size:1.06em}
button[data-testid="stNumberInputStepUp"],button[data-testid="stNumberInputStepDown"]{display:none}
div[data-testid="stHorizontalBlock"]{flex-wrap:wrap;row-gap:.6rem}
div[data-testid="stColumn"]{min-width:min(340px,100%)}
div[data-testid="stColumn"] div[data-testid="stColumn"]{min-width:min(118px,100%)}
.st-key-tradeoff_row div[data-testid="stColumn"]{min-width:min(200px,100%)}
@media(max-width:760px){.stMainBlockContainer{padding:3.2rem .8rem 2rem}.cs-hero .title{font-size:1.3rem}}
</style>""", unsafe_allow_html=True)


def _hero(eyebrow: str, title: str, desc: str, chips: list[str] | None = None) -> None:
    chip_html = "".join(f'<span class="cs-chip">{escape(c)}</span>' for c in (chips or []))
    st.markdown(f'<div class="cs-hero"><div class="eyebrow">{escape(eyebrow)}</div><div class="title">{escape(title)}</div>'
                f'<div class="desc">{escape(desc)}</div>{chip_html}</div>', unsafe_allow_html=True)


def _kpis(items: list[tuple]) -> None:
    """KPI cards: (label, value[, unit[, note[, tone]]]); tone good|warn|bad|navy."""
    cards = []
    for it in items:
        label, value = it[0], it[1]
        unit = it[2] if len(it) > 2 and it[2] else ""
        note = it[3] if len(it) > 3 and it[3] else ""
        tone = it[4] if len(it) > 4 and it[4] else ""
        u = f'<span class="u">{escape(str(unit))}</span>' if unit else ""
        n = f'<div class="n">{escape(str(note))}</div>' if note else ""
        cards.append(f'<div class="cs-kpi {tone}"><div class="k">{escape(str(label))}</div>'
                     f'<div class="v">{escape(str(value))}{u}</div>{n}</div>')
    st.markdown(f'<div class="cs-kpis">{"".join(cards)}</div>', unsafe_allow_html=True)


def _status_header(items: list[tuple[str, object]]) -> None:
    """Compact status cards (label, value) that wrap on narrow windows."""
    cards = "".join(
        f'<div class="cs-card"><div class="cs-k">{escape(str(k))}</div><div class="cs-v">{escape(str(v))}</div></div>'
        for k, v in items)
    st.markdown(f'<div class="cs-grid">{cards}</div>', unsafe_allow_html=True)


def _metrics(pairs: list[tuple[str, object]], per_row: int = 5) -> None:
    _status_header(pairs)


def _section(step, title: str, caption: str | None = None) -> None:
    badge = f'<span class="cs-step">{escape(str(step))}</span>' if step is not None else ""
    st.markdown(f'<div class="cs-sec">{badge}{escape(title)}</div>', unsafe_allow_html=True)
    if caption:
        st.markdown(f'<div class="cs-sec-cap">{escape(caption)}</div>', unsafe_allow_html=True)


def _callout(kind: str, title: str, body: str) -> None:
    st.markdown(f'<div class="cs-callout {kind}"><div class="t">{escape(title)}</div>{escape(body)}</div>',
                unsafe_allow_html=True)


def _format_number(value, digits: int = 3) -> str:
    try:
        number = float(value)
        return f"{number:.{digits}f}" if np.isfinite(number) else "—"
    except (TypeError, ValueError):
        return "—"


def _pct(value, digits: int = 2) -> str:
    try:
        v = float(value)
        return f"{100 * v:.{digits}f}%" if np.isfinite(v) else "—"
    except (TypeError, ValueError):
        return "—"


def _capture_chart_run(result: dict | None) -> None:
    global _CHART_ARCHIVE_RUN_DIR
    run_dir = result.get("run_dir") if result else None
    _CHART_ARCHIVE_RUN_DIR = Path(run_dir) if run_dir else None


def _archive_chart(fig, key: str) -> None:
    """Save the first version of every chart of a result into the run's ``visualizations`` folder (once per run
    and chart key in a session: serialising every figure again on each rerun would slow every click)."""
    if _CHART_ARCHIVE_RUN_DIR is None:
        return
    done = st.session_state.setdefault("_charts_archived", set())
    mark = (str(_CHART_ARCHIVE_RUN_DIR), str(key))
    if mark in done:
        return
    done.add(mark)
    try:
        payload = fig.to_json()
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
        directory = _CHART_ARCHIVE_RUN_DIR / "visualizations"
        directory.mkdir(parents=True, exist_ok=True)
        slug = safe_filename(str(key)) or "chart"
        filename = f"{slug}_{digest}.json.gz"
        title = getattr(getattr(fig.layout, "title", None), "text", None) or str(key)
        with _CHART_ARCHIVE_LOCK:
            chart_path = directory / filename
            if not chart_path.exists():
                temp_chart = chart_path.with_suffix(chart_path.suffix + ".tmp")
                with gzip.open(temp_chart, "wt", encoding="utf-8") as stream:
                    stream.write(payload)
                temp_chart.replace(chart_path)
            index_path = directory / "index.json"
            index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {"charts": []}
            existing = {entry["file"] for entry in index["charts"]}
            if filename not in existing:
                index["charts"].append({"key": str(key), "title": str(title), "file": filename})
                temp_path = index_path.with_suffix(".tmp")
                temp_path.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
                temp_path.replace(index_path)
    except (OSError, TypeError, ValueError, RuntimeError) as exc:
        if not st.session_state.get("chart_archive_error_shown"):
            st.session_state["chart_archive_error_shown"] = True
            st.warning(f"交互图表未能保存到历史记录：{exc}")


def _chart(fig, key: str, **kw):
    _archive_chart(fig, key)
    return st.plotly_chart(fig, theme=None, key=key, config=PLOTLY_CONFIG, **kw)


def _card(name: str):
    """Bordered white card (keyed container, styled by the st-key-card_ class)."""
    return st.container(border=True, key=f"card_{name}")


def _goto(page: str) -> None:
    st.session_state["page"] = page


# --------------------------------------------------------------------------- background jobs

def _input_digest(case, args, options):
    """Identify the actual solve inputs before filenames are rewritten in the run snapshot."""
    def file_hash(path):
        p = Path(path)
        return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None

    from cspaps.config import FILE_SETTINGS

    settings = case.to_dict()
    for section, attr in FILE_SETTINGS:
        path = settings[section].get(attr)
        if path:
            settings[section][attr] = file_hash(case.resolve(path))
    inputs = {k: v for k, v in options.items() if k not in ("progress", "cancel") and v is not None}
    for key in ("dni_map", "forecast_dni_map", "prev_aims"):
        if key in inputs:
            inputs[key] = file_hash(inputs[key])
    payload = json.dumps([settings, args, inputs], sort_keys=True, default=wf._default)
    return hashlib.sha256(payload.encode()).hexdigest()


class Job:
    def __init__(self, fn, *args, input_digest=None, expected_s: float | None = None, **kwargs):
        from cspaps.progress import ProgressTracker

        self.input_digest = input_digest
        # progress messages -> stage fraction and remaining time (``expected_s``: the depth's time estimate)
        self.tracker = ProgressTracker(expected_total_s=expected_s)
        self.messages: list[str] = self.tracker.messages
        self.result = None
        self.error: str | None = None
        self.cancel = threading.Event()
        self.cancellable = "cancel" in kwargs
        self.started = _time.time()
        if "progress" in kwargs:
            kwargs["progress"] = self.tracker
        if "cancel" in kwargs:
            kwargs["cancel"] = self.cancel.is_set
        self.thread = threading.Thread(target=self._run, args=(fn, args, kwargs), daemon=True)
        if os.environ.get("CSPAPS_GUI_SYNC"):  # tests: run in the script thread
            self._run(fn, args, kwargs)
        else:
            self.thread.start()

    def _run(self, fn, args, kwargs):
        try:
            self.result = fn(*args, **kwargs)
            if self.input_digest:
                self.result["input_digest"] = self.input_digest
        except Exception:  # noqa: BLE001
            self.error = traceback.format_exc()

    @property
    def done(self) -> bool:
        return not self.thread.is_alive()

    def collect(self, key: str) -> None:
        if self.error:
            st.session_state[f"err_{key}"] = self.error
        else:
            st.session_state[f"res_{key}"] = self.result
            st.session_state.pop(f"err_{key}", None)


def _job_button(key: str, label: str, fn, *args, cancellable: bool = False, help: str | None = None,
                blockers: list[str] | None = None, completed_case=None, **kwargs) -> str | None:
    """Start a background job; the result lands in st.session_state['res_<key>'].

    The button is disabled while the case is invalid or any input problem is
    pending (``INPUT_ERRORS`` + ``blockers``), so a stale value is never solved.
    """
    case, err = _case() if completed_case is None else (completed_case, None)
    problems = (list(INPUT_ERRORS) if completed_case is None else []) + list(blockers or []) + ([f"参数有误：{err}"] if err else [])
    if problems:
        st.button(label, key=f"btn_{key}", type="primary", disabled=True, width="stretch")
        st.error("无法开始计算：" + "；".join(dict.fromkeys(problems)))
        return
    digest = _input_digest(case, args, kwargs) if key in ("lv", "single", "opt", "recalc") else None
    job = st.session_state.get(f"job_{key}")
    if job is None or job.done:
        st.caption(f"计算设备：{_device_summary()}（在左侧“计算资源”里更改）")
        if st.button(label, key=f"btn_{key}", type="primary", help=help, width="stretch"):
            if cancellable:
                kwargs["cancel"] = True
            # the chosen depth's time estimate (if a depth was chosen for this task) for the overall remaining time
            expected = st.session_state.get(f"expected_s_{DEPTH_TASK_OF_JOB.get(key, '')}")
            job = Job(fn, case, RESULTS, *args, input_digest=digest, expected_s=expected, **kwargs)
            job.device = _device_summary()
            if os.environ.get("CSPAPS_GUI_SYNC"):
                job.collect(key)
            else:
                st.session_state[f"job_{key}"] = job
            st.rerun()
    if st.session_state.get(f"job_{key}") is not None:
        _job_status(key)
    return digest


# job key -> depth task of ``_depth_selector`` (whose time estimate the progress display uses)
DEPTH_TASK_OF_JOB = {"single": "aim"}


@st.fragment(run_every=1.0)
def _job_status(key: str) -> None:
    job = st.session_state.get(f"job_{key}")
    if job is None:
        return
    if not job.done:
        from cspaps.progress import describe_zh

        state = job.tracker.state()
        msg = _progress_zh(state.message) if state.message else "计算中…"
        if state.fraction is not None:  # a counter: bar of the current stage
            st.progress(min(max(state.fraction, 0.0), 1.0), text=f"⏳ {msg}")
        elif state.overall_remaining_s is not None and job.tracker.expected_total_s:
            st.progress(min(state.elapsed_s / job.tracker.expected_total_s, 0.99), text=f"⏳ {msg}")
        else:
            st.info(f"⏳ {msg}")
        st.caption(describe_zh(state) + (f" · 计算设备：{job.device}" if getattr(job, "device", None) else ""))
        if job.cancellable and st.button("取消", key=f"cancel_{key}"):
            job.cancel.set()
        return
    del st.session_state[f"job_{key}"]
    job.collect(key)
    st.rerun(scope="app")


def _progress_zh(msg: str) -> str:
    rules = [("certifying", "计算最优性证书"), ("weight ", "权衡曲线"), ("replay step", "回放步")]
    for key, zh in rules:
        if msg.startswith(key):
            return f"{zh} · {msg}"
    return msg


def _job_error(key: str) -> None:
    err = st.session_state.get(f"err_{key}")
    if err:
        if "MemoryShortage" in str(err):
            st.error("内存不够，这一步没有开始算（电脑本身没有受影响）。其他计算正占着内存，或这台电脑放不下这个规模："
                     "可以等其他计算结束后再算、减少左侧“并行进程数”，或在参数设置里减少候选瞄准点。")
        else:
            st.error("计算失败")
        with st.expander("详细错误"):
            st.code(err)


def _contributors(case, fld, t, dni, aim, active, az, z, top=6):
    ts, el, s_az, _ = sun_state(case, t)
    snap = evaluate(case, fld, el, s_az, dni, aim=aim, active=active)
    b = snap.beams
    if b is None or not len(b["power"]):
        return pd.DataFrame(), 0.0
    p = surface_point(case.receiver, np.array([az]), np.array([z]))
    f = footprints_at(p, surface_normal(np.array([az])), b["aim_xyz"], b["t"], b["sigma"], b["power"])[:, 0]
    order = np.argsort(-f)[:top]
    idx = b["index"][order]
    df = pd.DataFrame({"镜子 ID": fld.ids[idx], "贡献通量 (kW/m²)": np.round(f[order] / 1e3, 2),
                       "占比": np.round(f[order] / max(f.sum(), 1e-9), 3), "DNI (W/m²)": np.round(np.asarray(dni)[idx], 1)})
    return df, float(f.sum() / 1e3)

# --------------------------------------------------------------------------- site, weather and field inputs

def _weather_site_check(case) -> None:
    """Weather source line; a warning when the site moved away from the weather file's site."""
    lat, lon = case.site.latitude, case.site.longitude
    ws = st.session_state.get("weather_site")
    if case.weather.source == "file":
        name = Path(case.weather.file).name
        origin = (f"（对应站址 {ws[0]:.3f}°N, {ws[1]:.3f}°E）"
                  if ws and ws[2] == case.weather.file and ws[0] is not None else "")
        st.caption(f"气象数据：逐时 DNI 文件 {name}{origin}")
        moved = (ws is not None and ws[2] == case.weather.file and ws[0] is not None
                 and (abs(ws[0] - lat) > 0.05 or abs(ws[1] - lon) > 0.05))
        if moved:
            _callout("warn", "站址已修改，气象文件仍属于原站址",
                     f"当前站址 {lat:.3f}°N, {lon:.3f}°E，气象文件对应 {ws[0]:.3f}°N, {ws[1]:.3f}°E。"
                     "请下载新站址的逐时 DNI、上传实测气象文件，或改用晴空模型。")
    else:
        st.caption("气象数据：晴空模型（Meinel，按海拔修正）")


def _weather_panel(case, key: str) -> None:
    """Weather source of the case; warns when the site moved away from the weather file's site."""
    from cspaps.weather import fetch_power_dni

    case = _case()[0] or case  # include edits made by the widgets above in this run
    data = st.session_state["case_dict"]
    lat, lon = case.site.latitude, case.site.longitude
    _weather_site_check(case)
    c1, c2 = st.columns(2)
    year = case.annual.year
    if c1.button(f"下载 NASA POWER {year} 年逐时 DNI", key=f"power_{key}",
                 help="从 NASA POWER 下载当前经纬度的逐时直射辐照度（需要联网），按站址时区换算到每小时中点。"):
        path = UPLOADS / f"nasa_power_dni_{lat:.4f}_{lon:.4f}_{year}.csv"
        try:
            with st.spinner("正在下载 NASA POWER 逐时 DNI …"):
                info = fetch_power_dni(lat, lon, year, case.site.timezone, path)
            data["weather"] = {"source": "file", "file": str(path)}
            st.session_state["weather_site"] = (lat, lon, str(path))
            st.session_state["weather_msg"] = (f"已下载 {info['n_hours']} 小时，"
                                               f"峰值 {info['peak_dni_w_m2']:.0f} W/m²")
            st.session_state["ver"] += 1
            st.rerun()
        except Exception as exc:  # noqa: BLE001 - network or service problems are shown to the user
            st.error(f"下载失败：{exc}。可改用晴空模型或上传气象文件。")
    if c2.button("改用晴空模型", key=f"clear_{key}"):
        data["weather"] = {"source": "clear_sky"}
        data.setdefault("sun", {})["dni_model"] = "meinel"
        st.session_state["ver"] += 1
        st.rerun()
    if st.session_state.get("weather_msg"):
        st.success(st.session_state.pop("weather_msg"))
    wup = st.file_uploader("上传气象文件（EPW，或 CSV 两列 time,dni，当地时间、W/m²）", type=["epw", "csv"],
                           key=f"weather_up_{key}")
    if wup is not None and st.session_state.get(f"weather_loaded_{key}") != (wup.name, wup.size):
        path = _save_upload(wup)
        if path.suffix.lower() == ".csv":
            head = read_user_csv(path, nrows=5)
            if not {"time", "dni"} <= set(head.columns):
                INPUT_ERRORS.append("气象 CSV 需要 time,dni 两列")
                return
        st.session_state[f"weather_loaded_{key}"] = (wup.name, wup.size)
        data["weather"] = {"source": "file", "file": str(path)}
        st.session_state["weather_site"] = (lat, lon, str(path))
        st.session_state["ver"] += 1
        st.rerun()


def _field_inputs(case) -> None:
    """Problem 1 inputs: heliostat coordinates (CSV import), heliostat size, receiver position and size."""
    data = st.session_state["case_dict"]
    fspec = data.setdefault("field", {})
    try:
        fld = build_field(case)
        n_txt = f"{fld.n} 面定日镜"
        if not fld.n or fld.dropped:
            INPUT_ERRORS.append(f"场界内 {fld.n} 面，场界或禁排区排除 {len(fld.dropped)} 面。请核对固定镜场坐标。")
    except Exception as exc:  # noqa: BLE001
        n_txt = f"无法读取：{exc}"
        INPUT_ERRORS.append("镜场坐标无法读取")
    src = (f"导入坐标 {Path(case.field.layout_file).name}" if case.field.layout_file else "布置生成器")
    st.caption(f"镜场来源：{src} · {n_txt}")
    up = st.file_uploader("导入镜场坐标 CSV（列 id,x,y[,z]，单位 m，x 东、y 北、原点为塔底）", type=["csv"], key="field_csv")
    if up is not None and st.session_state.get("field_csv_loaded") != (up.name, up.size):
        df = read_user_csv(up)
        up.seek(0)
        if not {"x", "y"} <= set(df.columns):
            st.error("镜场 CSV 需要 x、y 两列（可选 id、z）。")
            INPUT_ERRORS.append("镜场 CSV 缺少 x、y 列")
        elif "id" in df and df["id"].duplicated().any():
            st.error("镜场 CSV 的 id 有重复。")
            INPUT_ERRORS.append("镜场 CSV 的 id 重复")
        else:
            fspec["layout_file"] = str(_save_upload(up))
            st.session_state["field_csv_loaded"] = (up.name, up.size)
            st.session_state["ver"] += 1
            st.rerun()
    c1, c2 = st.columns(2)
    template = "id,x,y,z\n1,0.0,80.0,5.0\n2,15.0,95.0,5.0\n3,-15.0,95.0,5.0\n"
    c1.download_button("下载坐标模板", template.encode("utf-8"), file_name="field_template.csv", width="stretch")
    if case.field.layout_file and case.field.generator and c2.button("改回生成器镜场", width="stretch"):
        fspec["layout_file"] = None
        st.session_state.pop("field_csv_loaded", None)
        st.session_state["ver"] += 1
        st.rerun()
    st.caption("吸热器（圆柱）中心三维坐标与尺寸")
    _receiver_center_inputs(case)
    _fields("receiver", ["diameter", "height"])
    _fields("receiver", ["tower_diameter", "tower_height"])
    st.caption("定日镜尺寸")
    _fields("heliostat", ["width", "height", "pivot_height"], n_cols=3)


# --------------------------------------------------------------------------- overview

def _overview_details(case) -> None:
    rec, hel = case.receiver, case.heliostat
    try:
        fld = build_field(case)
    except Exception as exc:  # noqa: BLE001
        st.error(f"无法生成镜场：{exc}")
        return
    _kpis([
        ("定日镜", f"{fld.n:,}", "面", f"单镜 {hel.width:g} × {hel.height:g} m"),
        ("总反射面积", f"{fld.n * hel.area / 1e4:,.2f}", "万 m²", f"反射率 {hel.reflectivity:g} × 清洁度 {hel.cleanliness:g}"),
        ("吸热器", f"Ø{rec.diameter:g} × {rec.height:g}", "m", f"中心高 {rec.center[2]:g} m · {rec.n_panels} 块管屏"),
        ("通量上限", f"{rec.max_flux_kw_m2:g}", "kW/m²", f"安全裕度 {case.aps.safety_margin:.0%}"),
    ])
    _chart(plant_scene(case, fld.xyz, height=440), "ov_scene")


# --------------------------------------------------------------------------- first-time engineer workflows

TEMPLATES = {
    "heliostats": ("镜位表 heliostats.csv", "id,x,y,z\n1,0.0,80.0,5.0\n2,15.0,95.0,5.0\n",
                   "id 为镜子编号；x 向东、y 向北、z 向上，单位 m，原点为塔底；z 为镜面旋转中心高度，可省略（取定日镜参数里的高度）。"),
    "dni_points": ("DNI 测点表 dni_points.csv", "x,y,dni\n-200,-150,820\n180,210,905\n",
                   "x、y 为测点位置（m，塔底为原点）；dni 为" + DNI_DEFINITION + "。测点范围外的镜子取最近测点的值。"),
}
COORD_NOTE = "坐标约定：以塔底为原点，X 向东，Y 向北，Z 向上，单位 m；方位角从正北顺时针计。"


def _templates(keys: list[str], key: str) -> None:
    with _card(f"templates_{key}"):
        _section(None, "使用我的数据：先下载模板",
                 "每个模板含表头、两行样例和单位说明。填好后在下面的步骤里导入；不确定时可以先用示例试算。")
        cols = st.columns(len(keys))
        for col, k in zip(cols, keys):
            title, text, note = TEMPLATES[k]
            with col:
                st.markdown(f"**{title}**")
                st.code(text.strip(), language="text")
                st.caption(note)
                st.download_button("下载模板", text.encode("utf-8"), file_name=title.split()[-1].split("（")[0],
                                   key=f"tpl_{key}_{k}", width="stretch")


def _start_example() -> None:
    path = DEFAULT_CASE
    _load_into_state(yaml.safe_load(path.read_text(encoding="utf-8")), path.parent,
                     {"kind": "demo", "path": str(path)})
    _start_current()


def _start_current() -> None:
    st.session_state["page"] = "瞄准优化"
    st.session_state.pop("own_data", None)


def _start_own() -> None:
    _start_current()
    st.session_state["own_data"] = "aps"


def _task_buttons(case) -> None:
    if case is not None and not st.session_state.get("demo_data"):
        st.button(f"▶ 用当前算例开始：{case.name}", key="home_aps_current", type="primary", on_click=_start_current,
                  width="stretch", help="进入工作区，使用左侧已经载入的算例和它的镜场、气象文件。")
        a, b = st.columns(2)
        a.button("使用我的数据（模板）", key="home_aps_own", on_click=_start_own, width="stretch",
                 help="进入工作区并显示数据模板；当前算例保持不变。")
        b.button("改用演示算例试算", key="home_aps_demo", on_click=_start_example, width="stretch",
                 help=f"载入内置演示算例，替换当前的 {case.name}（之后可在左侧“载入算例”重新打开）。")
    else:
        a, b = st.columns(2)
        a.button("用示例试算", key="home_aps_demo", type="primary", on_click=_start_example,
                 width="stretch", help="载入内置演示算例并进入工作区。")
        b.button("使用我的数据", key="home_aps_own", on_click=_start_own, width="stretch",
                 help="进入工作区并显示数据模板；自己的算例可在左侧“载入算例”打开。")


FILE_LABEL_ZH = {"weather.file": "气象数据", "field.layout_file": "镜场坐标", "scenarios.file": "工况表",
                 "scenarios.map_file": "DNI 地图", "scenarios.validation_file": "复核工况表"}


def _data_note(case) -> str:
    """Where the loaded case and its data come from (follows the case, never a stale flag)."""
    src = st.session_state.get("case_source") or {}
    origin = {"demo": "内置演示算例：镜场与吸热器为模拟设计输入", "upload": "上传的算例",
              "run": f"运行记录 {Path(src.get('path', '')).name} 的输入"}.get(src.get("kind"))
    if origin is None:
        origin = f"本机文件 {src.get('path', st.session_state.get('base_dir', ''))}"
    fld = case.field
    field = (f"镜场坐标 {Path(fld.layout_file).name}" if fld.layout_file
             else f"镜场由生成器 {(fld.generator or {}).get('type', 'radial_staggered')} 生成")
    weather = (f"气象文件 {Path(case.weather.file).name}" if case.weather.source == "file" and case.weather.file
               else f"晴空 DNI 模型（{case.sun.dni_model}）")
    return f"当前算例 {case.name}：{origin} · {field} · {weather}。"


def _demo_chip() -> list[str]:
    return ["演示数据"] if st.session_state.get("demo_data") else []


def _task_card(tag: str, title: str, need: list[str], get: list[str]) -> None:
    st.markdown(f'<div class="cs-flow"><div class="tag">{escape(tag)}</div><div class="h">{escape(title)}</div>'
                '<div class="p"><b>手里需要有什么</b></div><ul>' + "".join(f"<li>{escape(x)}</li>" for x in need) +
                '</ul><div class="p"><b>完成后能拿到什么</b></div><ul>' + "".join(f"<li>{escape(x)}</li>" for x in get) +
                "</ul></div>", unsafe_allow_html=True)


def _selected_id(event) -> int | None:
    pts = getattr(getattr(event, "selection", None), "points", None) or []
    for p in pts:
        cd = p.get("customdata")
        if cd is not None:
            return int(np.atleast_1d(cd)[0])
    return None


def _site_check(case, layouts: dict, key: str, height: int = 500) -> None:
    """Step 1: plan view with north arrow and scale; click a mirror to check its ID, coordinates and size."""
    sel = st.session_state.get(f"site_sel_{key}")
    ev = _chart(site_preview(case, layouts, sel, height=height), f"site_{key}",
                on_select="rerun", selection_mode=("points",))
    picked = _selected_id(ev)
    if picked is not None and picked != sel:
        st.session_state[f"site_sel_{key}"] = picked
        st.rerun()
    st.caption(COORD_NOTE + " 虚线为场地边界，红色点线为塔周禁排区。点一面镜可核对编号、坐标和尺寸。")
    if sel is not None:
        rows = []
        for label, (xyz, ids) in layouts.items():
            k = np.flatnonzero(np.asarray(ids) == sel)
            if k.size:
                p = np.asarray(xyz)[k[0]]
                r = float(np.hypot(p[0] - case.receiver.center[0], p[1] - case.receiver.center[1]))
                rows.append({"镜场": label, "镜子编号": sel, "x 东 (m)": round(p[0], 3), "y 北 (m)": round(p[1], 3),
                             "z 上 (m)": round(p[2], 3), "距塔 (m)": round(r, 1),
                             "镜面 (m)": f"{case.heliostat.width:g} × {case.heliostat.height:g}"})
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True)


def _default_time(case) -> pd.Timestamp:
    """The instant a time picker starts at: the case's ``realtime.start``, or -- when the case reads a weather
    file that does not cover it -- the sunniest record of that file."""
    from cspaps.sun import weather_coverage

    t = pd.Timestamp(case.realtime.start)
    try:
        cov = weather_coverage(case)
    except Exception:  # noqa: BLE001 - missing file: reported elsewhere
        cov = None
    if cov is None:
        return t
    local = t.tz_localize(case.site.timezone) if t.tzinfo is None else t
    if cov["first"] - cov["tolerance"] <= local <= cov["last"] + cov["tolerance"]:
        return t
    return cov["suggested"].tz_localize(None)


def _weather_window(case, stamp: str) -> None:
    """Under a time picker: the span of the case's weather file, and a blocking error if ``stamp`` is outside it
    (the file says nothing about that instant)."""
    from cspaps.sun import weather_coverage

    try:
        cov = weather_coverage(case)
    except Exception:  # noqa: BLE001
        return
    if cov is None:
        return
    st.caption(f"气象文件 {Path(case.weather.file).name} 覆盖 {cov['first']:%Y-%m-%d %H:%M} – {cov['last']:%Y-%m-%d %H:%M}"
               f"（{cov['n']} 条，间隔 {cov['step'].total_seconds() / 60:.0f} min）。")
    t = pd.Timestamp(stamp)
    t = t.tz_localize(case.site.timezone) if t.tzinfo is None else t
    if not cov["first"] - cov["tolerance"] <= t <= cov["last"] + cov["tolerance"]:
        msg = (f"所选时刻 {t:%Y-%m-%d %H:%M} 不在气象文件的时间范围内，无法取得该时刻的 DNI；"
               f"请选 {cov['first']:%Y-%m-%d %H:%M} 到 {cov['last']:%Y-%m-%d %H:%M} 之间的时刻"
               f"（例如 {cov['suggested']:%Y-%m-%d %H:%M}），或把气象来源改为晴空模型。")
        st.error(msg)
        INPUT_ERRORS.append("所选时刻不在气象文件范围内")


@st.cache_data(show_spinner=False)
def _sun_info(case_yaml: str, base_dir: str, stamp: str):
    try:
        case = case_from_dict(yaml.safe_load(case_yaml), base_dir=base_dir)
        ts, el, az, dni = sun_state(case, stamp)
        return float(el), float(az), float(dni)
    except Exception:  # noqa: BLE001 - informational only
        return None


def _dni_upload_check(case, upload, fld) -> list[str]:
    """Preview and row-level check of an uploaded DNI point table; returns blocking problems."""
    from cspaps.clouds import check_dni_table, coverage_of_points, load_dni_map

    try:
        raw = read_user_csv(upload, dtype=str, keep_default_na=False)
    except Exception as exc:  # noqa: BLE001
        upload.seek(0)
        return [f"无法读取文件：{exc}"]
    upload.seek(0)
    clean, problems = check_dni_table(raw)
    bad_rows = {p["row"] - 1 for p in problems if p["row"] is not None}
    if problems:
        for p in problems[:6]:
            st.error(p["message"])
        if len(problems) > 6:
            st.error(f"另有 {len(problems) - 6} 处错误。")
        view = raw.copy()
        view.index = np.arange(1, len(view) + 1)
        st.dataframe(view.style.apply(lambda r: ["background-color: #f8d7d3" if r.name - 1 in bad_rows else ""
                                                 for _ in r], axis=1), height=220)
        st.caption("红色为需要修改的行（行号不含表头）。其余设置都已保留，改好文件后重新导入即可继续。")
        return ["DNI 文件有错误行，请按提示修改后重新导入"]
    tmp = UPLOADS / f"_check_{upload.name}"
    UPLOADS.mkdir(parents=True, exist_ok=True)
    clean.to_csv(tmp, index=False)
    dni = load_dni_map(tmp, fld.xyz)
    pts = clean[["x", "y"]].to_numpy(float)
    inside = coverage_of_points(pts, fld.xyz[:, :2])
    st.caption(f"已读取 {len(clean)} 个测点，DNI {clean['dni'].min():.0f}–{clean['dni'].max():.0f} W/m²，按位置插值到每面定日镜。")
    if (~inside).any():
        _callout("warn", f"{int((~inside).sum())} 面镜在测点范围外",
                 "这些镜子（红圈）取最近测点的 DNI（外推），结果对它们的日照更不确定。可以补测点覆盖整个镜场。")
    _chart(dni_points_preview(case, pts, clean["dni"].to_numpy(float), fld.xyz, dni, inside), "dni_upload_prev")
    return []


def _run_summary(items: list[tuple[str, str]]) -> None:
    _status_header(items)


def page_overview(case) -> None:
    _hero("CSP-APS · 塔式光热镜场", "镜场瞄准策略",
          "给定镜位和日照条件，检查目标点、吸热功率与 AFD 余量。进入云影回放可评估遮云和云散时的调度。",
          ([case.name] if case else []) + _demo_chip())
    c1, c2 = st.columns(2, gap="large")
    with c1:
        _task_card("静态 APS", "计算瞄准点",
                   ["镜位、镜面与吸热器尺寸", "选定时刻的站址气象或 DNI 测点"],
                   ["逐镜瞄准点与投入状态", "吸收功率、热点与允许热流余量"])
        _task_buttons(case)
    with c2:
        _task_card("动态 APS", "回放云影调度",
                   ["当前算例与回放起点", "云影轨迹及控制周期"],
                   ["云遮与云散前后的功率变化", "热点、散焦和调度指令"])
        st.button("进入云影回放", key="home_cloud", on_click=_goto, args=("云影回放",),
                  disabled=case is None, width="stretch")
    if case is None:
        st.warning("当前算例参数无效，请在「参数设置」中修正。")
        return
    st.caption(_data_note(case))
    with st.expander("当前算例概况与三维视图"):
        _overview_details(case)
    if single := st.session_state.get("res_single"):
        _section(None, "本次会话的最新结果")
        summary = single["summary"]
        _kpis([("瞄准方案 · 吸收功率", f"{summary['absorbed_power_mw']:.2f}", "MW",
                summary["time"][:16].replace("T", " "))])


# --------------------------------------------------------------------------- problem 1: aim points

GOALS = {"power": "吸收功率最大", "weighted": "功率 + 均匀度（权重 λ）", "cv_limit": "均匀度上限（CV ≤ ε）"}
DNI_SOURCES = {"site": "站址气象（全场均匀 DNI）", "cloud": "云影场景（模拟空间分布）", "upload": "导入实测 DNI 分布"}


def page_aps(case) -> None:
    _hero("静态 APS · 运行调度", "瞄准点优化（APS）",
          "在给定镜场与 DNI 工况下，选择每面镜的瞄准位置。"
          "调整均匀性权重或 CV 上限，查看吸收功率、热点"
          "及目标差距。",
          [f"{case.name}" if case else "算例无效"] + ([f"{build_field(case).n} 面定日镜",
                                                       f"吸热器中心 ({', '.join(f'{c:g}' for c in case.receiver.center)}) m"]
                                                      if case else []) + _demo_chip())
    if case is None:
        st.warning("请先在「参数设置」中修正当前算例。")
        return
    ver = st.session_state["ver"]
    data = st.session_state["case_dict"]
    result_tab = None
    with _card("aps_preview"):
        _section(None, "场地预览", "核对镜场与场地边界、塔位和禁排区的相对位置。")
        fld = build_field(case)
        _site_check(case, {"镜场": (fld.xyz, fld.ids)}, "aps")
    if st.session_state.get("res_single") is not None:
        result_tab, left = st.tabs(["计算结果", "调整参数"])
    else:
        left = st.container()
    up_now = up_fc = up_prev = None
    with left:
        if st.session_state.get("own_data") == "aps":
            _templates(["heliostats", "dni_points"], "aps")
        with _card("aps_conditions"):
            _section(1, "运行工况", "选择时刻与镜场 DNI 分布。太阳位置由经纬度和时区计算。")
            default_time = _default_time(case)
            c1, c2 = st.columns(2)
            date = c1.date_input("日期", value=default_time.date(), key=f"s_date:{case.name}")
            tm = c2.time_input("当地时间", value=default_time.time(), key=f"s_time:{case.name}", step=300)
            _weather_window(case, f"{date} {tm}")
            with st.expander("镜场坐标、定日镜与吸热器（给定条件）", expanded=bool(case.field.layout_file)):
                _field_inputs(case)
            info = _sun_info(case.to_yaml(), st.session_state["base_dir"], f"{date} {tm}")
            if info:
                st.caption(f"太阳方向由站址和当地时间计算：高度角 {info[0]:.1f}°，方位角 {info[1]:.0f}°（北 0°、东 90°）。")
            st.caption(DNI_DEFINITION + "。")
            dni_src = st.radio("日照（DNI）怎样分布", list(DNI_SOURCES), format_func=DNI_SOURCES.get, key="aps_dni_src",
                               help="站址气象：全场同一 DNI；云影场景：按回放设置生成云影，DNI 随镜位变化；"
                                    "导入：CSV (x, y, dni) 插值到每面镜。")
            aps_blockers = []
            if dni_src == "site" and info:
                _callout("info", "本次按全场相同日照估算",
                         f"站址气象在该时刻的 DNI 为 {info[2]:.0f} W/m²，每面镜都读这个值。有测点图时改选“导入实测 DNI 分布”。")
            if dni_src == "upload":
                up_now = st.file_uploader("当前镜场 DNI（CSV x,y,dni，W/m²）", type=["csv"], key="s_now")
                if up_now is None:
                    aps_blockers.append("请上传当前镜场 DNI 分布")
                else:
                    try:
                        fld_now = build_field(case)
                        aps_blockers += _dni_upload_check(case, up_now, fld_now)
                    except Exception as exc:  # noqa: BLE001
                        aps_blockers.append(f"镜场无法读取：{exc}")
            else:
                with st.expander("站址与气象数据"):
                    _fields("site", ["latitude", "longitude", "elevation_m", "timezone"])
                    _weather_panel(case, "aps")
            with st.expander("预报 DNI（可选）"):
                up_fc = st.file_uploader("预测时段最高 DNI（CSV x,y,dni）", type=["csv"], key="s_fc",
                                         help="用于避免云层移开后预测时段内吸热器局部热流超限。")
        with _card("aps_initial"):
            up_prev = _initial_state_inputs(case)
        with _card("aps_goal"):
            _section(3, "优化目标", "λ 是均匀性的重要性超参数：λ = 0 只追求功率，λ 越大越重视受热均匀。")
            uni = data.setdefault("uniformity", {})
            current = case.uniformity.mode if case.uniformity.enabled else "power"
            goal = st.radio("目标", list(GOALS), index=list(GOALS).index(current), format_func=GOALS.get,
                            key=f"aps_goal:{ver}", label_visibility="collapsed")
            uni["enabled"] = goal != "power"
            if goal == "weighted":
                uni["mode"] = "weighted"
                st.markdown("**更重视吸热量 ↔ 更重视受热均匀**")
                uni["weight"] = float(st.slider("均匀度权重 λ", 0.0, 2.0, float(case.uniformity.weight), 0.05,
                                                key=f"{ver}:uniformity.weight", help=HELP["uniformity.weight"]))
                st.latex(r"\max\;P_{abs}-\lambda\,A_H\,\sigma_H")
            elif goal == "cv_limit":
                uni["mode"] = "cv_limit"
                uni["max_cv"] = float(st.number_input("允许的二维 CV 上限 ε", min_value=0.01, max_value=5.0,
                                                      value=float(case.uniformity.max_cv), step=0.05, format="%.3f",
                                                      key=f"{ver}:uniformity.max_cv", help=HELP["uniformity.max_cv"]))
                st.latex(r"\max\;P_{abs}\;\;\text{s.t.}\;\mathrm{CV}_{2D}\le\varepsilon")
            else:
                st.latex(r"\max\;P_{abs}\;\;\text{s.t.}\;Q_j\le(1-m)Q_j^{max}")
            st.caption(f"硬约束不随偏好改变：最大允许热流 {case.receiver.max_flux_kw_m2:g} kW/m²，安全裕度 "
                       f"{case.aps.safety_margin:.0%}（只允许使用上限的 {1 - case.aps.safety_margin:.0%}）。")
            with st.expander("考核区域、最低负荷与安全裕度"):
                _fields("uniformity", ["panels", "z_range", "min_load_mw"])
                _fields("aps", ["safety_margin", "allow_defocus"])
            with st.expander("候选瞄准点、算法与最优性证书"):
                methods = CHOICES["aps.method"]
                method = st.selectbox("瞄准算法", methods, index=methods.index(case.aps.method),
                                      format_func=lambda item: CHOICE_LABELS["aps.method"].get(item, item),
                                      help=HELP["aps.method"], key=f"s_method:{case.name}")
                _fields("aps", ["n_height_levels", "height_span", "azimuth_offsets_deg", "certify",
                                "certify_time_s", "certify_rounds", "coupled_exact_limit", "coupled_trials"])
        case, err = _case()
        if err:
            st.error(err)
            return
        stamp = f"{date} {tm}"
        try:
            n_now = build_field(case).n
        except Exception:  # noqa: BLE001
            n_now = 0
        depth = _depth_selector(case, "aim")
        case, err = _case()  # a depth chosen just now changed the settings
        if err:
            st.error(err)
            return
        _run_summary([("镜数", f"{n_now} 面"), ("时刻", stamp), ("日照", DNI_SOURCES[dni_src]),
                      ("考核区域", "整个吸热面" if not case.uniformity.panels and not case.uniformity.z_range else "部分区域"),
                      ("安全裕度", f"{case.aps.safety_margin:.0%}"), ("算法", CHOICE_LABELS["aps.method"].get(method, method)),
                      ("计算深度", _depth_label(depth))])
        digest = _job_button("single", "▶  计算瞄准方案", wf.task_aim, stamp, method=method, blockers=aps_blockers,
                    dni_map=_save_upload(up_now) if up_now else None,
                    forecast_dni_map=_save_upload(up_fc) if up_fc else None,
                    prev_aims=_save_upload(up_prev) if up_prev else None,
                    dni_source="cloud" if dni_src == "cloud" else "site", progress=True)
        _job_error("single")
    if st.session_state.get("res_recalc") is not None:  # the recomputation replaces the shown result
        st.session_state["res_single"] = st.session_state.pop("res_recalc")
        st.rerun()
    res = st.session_state.get("res_single")
    if res is not None and result_tab is not None:
        with result_tab:
            done = load_case(Path(res["run_dir"]) / "inputs_case.yaml")
            if res.get("input_digest") != digest:
                _callout("warn", "参数已修改，需要重新计算",
                         f"下面的结果对应上一次的参数（均匀度目标 "
                         f"{'λ = %g' % done.uniformity.weight if done.uniformity.enabled and done.uniformity.mode == 'weighted' else ('CV ≤ %g' % done.uniformity.max_cv if done.uniformity.enabled else '功率优先')}，"
                         f"安全裕度 {done.aps.safety_margin:.0%}）。可以在“调整参数”里改回，或重新计算。")
            _aps_results(res)
    _pareto_section(case, f"{date} {tm}", dni_src, up_now, up_prev)


def _aps_results(res: dict) -> None:
    _capture_chart_run(res)
    s, snap, fld = res["summary"], res["snapshot"], res["field"]
    run = Path(res["run_dir"])
    case = load_case(run / "inputs_case.yaml")
    inputs = json.loads((run / "run.json").read_text(encoding="utf-8"))["arguments"]
    aps, chk = s["aps"], s["flux_check"]
    cert = s.get("certificate")
    method = aps["method"]
    if inputs.get("dni_map"):
        source = f"上传 DNI 分布 · {Path(inputs['dni_map']).name}"
    elif inputs.get("dni_source") == "cloud":
        source = "云影场景（模拟空间分布）"
    elif case.weather.source == "file":
        source = f"站址气象文件 · {Path(case.weather.file).name.removeprefix('input_weather_')}"
    else:
        source = "晴空模型"
    uni_status = aps.get("uniformity_status", "not_checked" if case.uniformity.enabled else "disabled")
    eligible = (s["status"] == "ok" and chk["status"] == "ok"  # the safety margin is part of the constraint
                and uni_status in ("weighted", "feasible", "disabled"))
    state = STATE_ZH.get(s["status"], s["status"])
    if chk["status"] == "over_limit":
        state = "本方案通量超限"
    target = "功率优先"
    if case.uniformity.enabled:
        target = (f"CV ≤ {case.uniformity.max_cv:.3f}" if case.uniformity.mode == "cv_limit"
                  else f"λ = {case.uniformity.weight:g}")
    _section(None, "计算结果", f"{s['time'][:19].replace('T', ' ')} · {CHOICE_LABELS['aps.method'][method]} · {source}")
    _aps_headline(s, case, res, inputs)
    gap = cert.get("gap") if cert else None
    _kpis([
        ("吸收热功率", f"{s['absorbed_power_mw']:.3f}", "MW", f"截获 {s['intercepted_power_mw']:.3f} MW · DNI 均值 {s['dni_mean_w_m2']:.0f} W/m²"),
        ("考核区二维 CV", _format_number(aps.get("cv_2d_H", s.get("cv_2d")), 4), "",
         f"周向 {_format_number(aps.get('cv_circ_H', s.get('cv_circumferential')))} · 高度 {_format_number(aps.get('cv_height_H', s.get('cv_height')))}"),
        ("峰值通量（细网格复核）", f"{chk['peak_flux_kw_m2']:.0f}", "kW/m²",
         f"{chk['hotspot']['panel']} 号管屏 · 距上限 {chk['margin_to_limit_kw_m2']:.0f} kW/m²",
         "good" if chk["status"] == "ok" else ("warn" if chk["status"] == "margin_reduced" else "bad")),
        ("瞄准目标 J 的差距", f"≤ {_pct(gap)}" if gap is not None else "—", "",
         (f"相对离散候选集（每镜 {len(case.aps.azimuth_offsets_deg)}×{case.aps.n_height_levels} 个瞄准点）"
          f"在 {s['time'][:16].replace('T', ' ')} 的上界 {cert['upper_bound_mw']:.3f} MW；"
          f"相对连续瞄准的保守差距 {_pct(cert.get('continuous_gap'))}") if cert else "未计算证书",
         "good" if gap is not None and gap < 0.01 else ("warn" if gap is not None else "")),
        ("方案状态", state, "", f"散焦 {s['n_defocused']} 面 · 耗时 {aps.get('solve_time_s', 0):.1f} s",
         "good" if eligible else "bad"),
    ])
    st.caption(f"均匀度目标 {target} · {UNIFORMITY_ZH.get(uni_status, uni_status)} · "
               f"初始方案：{_initial_label(s.get('initial_state')) if method != 'center' else '无（中心瞄准不做优化）'}。"
               "二维 CV 是考核区吸收热流的面积加权标准差与均值之比，越小越均匀。")
    if cert:
        exist = s.get("existence") or {}
        mode_txt = {"power": "吸收功率", "weighted": f"P − λ·A_H·σ_H（λ = {cert.get('lambda')}）",
                    "cv_limit": f"吸收功率（CV ≤ {cert.get('epsilon')}）"}[cert["mode"]]
        if cert["status"] == "certified":
            proven = cert.get("global_optimum_proven_on_candidate_set")
            proof = {"exhaustive_joint_poses": "联合姿态已穷举", "joint_flux_support": "热流离散度支撑平面上界",
                     "unshaded_energy": "逐镜无互遮功率上界"}.get(cert.get("method"), "模型上界")
            _callout("ok" if proven else "info", "候选集全局最优" if proven else "已找到可行瞄准方案",
                     f"{proof} · 已检查 {cert.get('evaluated_joint_poses', 0)} 组姿态。"
                     f"{mode_txt} 的方案值为 {cert['objective_found_mw']:.4f} MW，上界为 "
                     f"{cert['upper_bound_mw']:.4f} MW，差距 ≤ {_pct(gap, 3)}。")
        elif cert["status"] == "certified_infeasible":
            _callout("bad", "已证明不存在满足要求的方案", exist.get("statement", "") +
                     "。请放宽 CV 上限或降低最低负荷。")
        else:
            _callout("warn", "未找到满足均匀度目标的方案", "当前目标下给出最接近目标的方案；上界为 "
                     f"{cert['upper_bound_mw']:.4f} MW。可放宽 CV 上限或增加候选瞄准点。")
    skipped = s.get("certificate_skipped")
    if skipped:
        _callout("info", "未计算最优性证书（上界与松弛取整）",
                 f"这个规模的证书模型约需 {skipped['needed_gb']:.0f} GB 内存，本机扣除留给系统的余量后只有 "
                 f"{skipped['free_gb']:.0f} GB 可用，为避免占满内存把电脑卡死，本次跳过。方案本身已按全部镜子的光束在细网格上"
                 "复核过热流上限。需要证书时可减少候选瞄准点或求解网格（参数设置 → 瞄准策略），或在内存更大的机器上计算。")
    if chk["status"] == "over_limit":
        st.error(f"第 {chk['hotspot']['panel']} 号管屏的复核热点超出设备限值 {chk['exceedance_kw_m2']:.1f} kW/m²。")
    elif s["status"] == "uniformity_infeasible":
        st.warning("本方案未达到均匀度或最低负荷要求，可调整瞄准策略后重新计算。")
    executed = st.session_state.get("single_executed") == str(run)
    if eligible:
        if executed:
            st.success("已记录人工确认（本次仿真会话）")
        elif st.button("记录为人工已确认"):
            st.session_state["single_executed"] = str(run)
            st.rerun()
    aims_top = pd.read_csv(res["files"]["aims_csv"])
    shade = aims_top.get("tower_shadow_fraction", pd.Series(0., index=aims_top.index))
    aims_top["瞄准状态"] = np.select([aims_top["active"] == 0, shade == 1, shade > 0],
                                       ["散焦", "保持瞄准 · 全塔影", "瞄准 · 部分塔影"], default="瞄准")
    st.markdown("**逐镜瞄准表**（完整表在“逐镜方案”中下载）")
    st.dataframe(aims_top[["id", "x", "y", "瞄准状态", "aim_azimuth_deg", "aim_z", "dni_w_m2", "p_receiver_kw"]].rename(columns={
        "id": "镜子 ID", "x": "x 东 (m)", "y": "y 北 (m)", "active": "工作", "aim_azimuth_deg": "瞄准方位 (°)",
        "aim_z": "瞄准高度 (m)", "dni_w_m2": "DNI (W/m²)", "p_receiver_kw": "送达功率 (kW)"}), hide_index=True, height=220)
    tabs = st.tabs(["吸热器热流与瞄准点", "单镜详情", "镜场与效率", "初始状态与移动", "三维瞄准示意", "最优性证书",
                    "效率与损失", "逐镜方案"])
    with tabs[0]:
        _full_field_flux(case, snap, chk)
        _section(None, "瞄准点与光斑（叠加在同一张热流图上）",
                 "下图只用于定位：在上面这张全场热流图上标出每面镜的瞄准点，并画出部分镜子的光斑轮廓。")
        color_by = st.radio("瞄准点着色", ["该镜 DNI", "镜子到塔的距离", "送达功率"], horizontal=True, key="s_aim_color")
        dist = np.hypot(fld.xyz[:, 0] - case.receiver.center[0], fld.xyz[:, 1] - case.receiver.center[1])
        vals, vlab = {"该镜 DNI": (snap.dni, "DNI (W/m²)"), "镜子到塔的距离": (dist, "距塔 (m)"),
                      "送达功率": (snap.power["intercept"] / 1e3, "送达 (kW)")}[color_by]
        _chart(receiver_aims_map(case, snap.grid, snap.flux, snap.aim_azimuth, snap.aim_z, snap.active, fld.ids, vals, vlab,
                                 title="瞄准点叠加图 · 底图为全部工作镜的叠加热流（× 为细网格复核热点）",
                                 hotspot=chk, height=460,
                                 spots=_spots(case, fld.xyz, snap.aim_azimuth, snap.aim_z, snap.sun_elevation,
                                              snap.sun_azimuth)), "s_rec")
        st.caption("每个点是一面定日镜的镜面中心光线在吸热器上的落点（瞄准点）。点越大，该镜的光斑越大；"
                   "悬停可查看镜子编号、光斑 σ（光束截面上的标准差）、光斑在吸热面上的 2σ 宽和高（约含 86% 光能）、"
                   "入射角与截获比例。点图例“光斑轮廓”可按真实尺寸画出每个光斑的 2σ 椭圆。"
                   "横轴按罗盘方位展开圆柱面：北 0°、东 90°。")
    with tabs[1]:
        _mirror_inspector(case, res)
    with tabs[2]:
        _field_efficiency(case, res)
    with tabs[3]:
        _moves_tab(case, res)
    with tabs[4]:
        l, r = st.columns(2)
        with l:
            _chart(_viewport(aim_scene_3d(case, fld.xyz, snap.dni, snap.aim_azimuth, snap.aim_z, snap.active,
                                          sun_angles=(snap.sun_elevation, snap.sun_azimuth), beam_power=snap.power["intercept"],
                                          shadow_fraction=snap.tower_fraction,
                                          title="镜面中心 → 瞄准点（抽样光束，镜子按 DNI 着色）"), 520), "s_scene3d")
        with r:
            _chart(_viewport(receiver_aims_3d(case, snap.grid, snap.flux, fld.xyz, snap.aim_azimuth, snap.aim_z, snap.active,
                                              snap.dni, fld.ids, beam_power=snap.power["intercept"],
                                              title="吸热器近景：入射热流与全部瞄准点"), 520), "s_rec3d")
        st.caption("想看某一面镜的完整光路（太阳光 → 镜面 → 光斑）和它的工作数据，请到“单镜详情”点选那面镜。")
    with tabs[5]:
        _certificate_tab(res, cert)
    with tabs[6]:
        _chart(loss_waterfall(s["power_mw"]), "s_waterfall")
        st.dataframe(pd.DataFrame({"效率": s["field_efficiency"]}).T.rename(columns=LOSS_ZH), hide_index=True)
    with tabs[7]:
        aims = pd.read_csv(res["files"]["aims_csv"])
        cols = ["id", "x", "y", "active", "aim_azimuth_deg", "aim_z", "aim_x", "aim_y", "dni_w_m2", "p_receiver_kw"]
        cols += [c for c in ("initial_aim_z", "aim_shift_m", "rotation_deg") if c in aims]
        st.dataframe(aims[cols].rename(columns={
            "id": "镜子 ID", "x": "x (m)", "y": "y (m)", "active": "工作", "aim_azimuth_deg": "瞄准方位 (°)",
            "aim_z": "瞄准高度 (m)", "aim_x": "瞄准点 x", "aim_y": "瞄准点 y", "dni_w_m2": "DNI (W/m²)",
            "p_receiver_kw": "送达功率 (kW)", "initial_aim_z": "初始瞄准高度 (m)", "aim_shift_m": "瞄准点移动 (m)",
            "rotation_deg": "镜面转角 (°)"}), hide_index=True, height=360)
        _show_files(res, images=[])


def _aps_headline(s: dict, case, res: dict, inputs: dict) -> None:
    """Result first, in plain words: absorbed power, the change against centre aiming, hotspot and margin."""
    p = s["absorbed_power_mw"]
    chk = s["flux_check"]
    mc = s.get("margin_check") or {}
    allowed = mc.get("allowed_fraction", 1 - case.aps.safety_margin)
    frac = mc.get("peak_fraction", chk.get("peak_to_limit", 0.0))
    peak = chk["peak_flux_kw_m2"]
    limit_kw = peak / frac if frac else case.receiver.max_flux_kw_m2
    if p <= 1e-9:
        tracking = int(res["snapshot"].active.sum())
        text = ("全部镜子散焦，吸收功率为零，CV 无法评价。" if not tracking
                else f"{tracking} 面镜保持瞄准，当前吸收功率为零，CV 无法评价。")
    else:
        text = f"采用目前的瞄准方案，接收器吸收 {p:.2f} MW。"
        ref = s.get("center_reference")
        if ref:
            d = p - ref["absorbed_power_mw"]
            verb = "降至" if peak < ref["peak_flux_kw_m2"] else "升至"
            text += (f"与中心瞄准相比{'少' if d < 0 else '多'}吸收 {abs(d):.2f} MW，最热点从 {ref['peak_flux_kw_m2']:.0f} "
                     f"{verb} {peak:.0f} kW/m²。")
        text += (f"最热点在第 {mc.get('hotspot_panel', chk['hotspot']['panel'])} 号管屏，距项目允许热流"
                 f"（上限的 {allowed:.0%}，{allowed * limit_kw:.0f} kW/m²）还有 {allowed * limit_kw - peak:.0f} kW/m²。")
    _callout("ok" if mc.get("within_margin", True) else "warn", "结果", text)
    if p > 1e-9 and not mc.get("within_margin", True):
        _callout("bad" if not mc.get("within_limit", True) else "warn", "超出项目安全裕度",
                 f"项目允许使用上限的 {allowed:.0%}，当前为 {frac:.0%}。热点在第 {mc.get('hotspot_panel')} 号管屏，"
                 f"方位 {mc.get('hotspot_azimuth_deg', 0):.0f}°、高度 {mc.get('hotspot_z_m', 0):.2f} m（图中 × 标记）。"
                 "请在允许热流范围内重新求解。")
        _job_button("recalc", "重新计算瞄准（贪心 APS，满足安全裕度）", wf.task_aim, inputs["time"], method="greedy",
                    completed_case=case, dni=inputs.get("dni"), dni_map=inputs.get("dni_map"),
                    forecast_dni_map=inputs.get("forecast_dni_map"), dni_source=inputs.get("dni_source", "site"),
                    progress=True)
        _job_error("recalc")
    with st.expander("CV 是什么意思"):
        st.write("CV（变异系数）= 表面热流的标准差 ÷ 平均值，数值越小，受热越均匀。吸收热功率以 MW 表示。")


LOSS_ZH = {"cosine": "余弦", "reflectivity": "反射/清洁", "shading": "阴影", "blocking": "遮挡",
           "attenuation": "大气衰减", "intercept": "截断"}


def _certificate_tab(res: dict, cert: dict | None) -> None:
    if not cert:
        st.info("本次计算未启用最优性证书（瞄准算法为中心瞄准，或在「候选瞄准点、算法与最优性证书」中关闭了证书）。")
        return
    exact = cert.get("method") == "exhaustive_joint_poses"
    rows = [
        ("证明范围", "离散候选瞄准点 · 联合镜面姿态 · 数值通量复核"),
        ("求解依据", "全部可选组合穷举" if exact else
         "无遮挡热流响应与离散度的支撑平面" if cert.get("method") == "joint_flux_support" else "无遮挡最大功率之和"),
        ("已评估组合", cert.get("evaluated_joint_poses", "—")),
        ("每镜候选瞄准点", cert.get("n_candidates")),
        ("均匀度网格（高 × 周向）", " × ".join(map(str, cert.get("objective_grid", [])))),
        ("方案目标 / 上界（MW）", f"{_format_number(cert.get('objective_found_mw'), 4)} / {_format_number(cert.get('upper_bound_mw'), 4)}"),
        ("目标差距", _pct(cert.get("gap"), 3)),
        ("任意连续瞄准位置的能量上界（MW）", _format_number(cert.get("continuous_upper_bound_mw"), 4)),
        ("相对连续瞄准上界的保守差距", _pct(cert.get("continuous_gap"), 3)),
    ]
    st.dataframe(pd.DataFrame(rows, columns=["项目", "结果"]).astype(str), hide_index=True)
    st.caption("每次评价都按各镜自己的瞄准位置重算阴影与遮挡。无互遮能量上界允许各镜独立取得最大功率，"
               "均匀性惩罚非负，因此同样界定加权目标的最大值。")
    st.divider()
    _section(None, "候选点加密收敛性",
             "证书针对离散候选瞄准点。在嵌套加密的候选网格上（每级包含上一级，方位与高度步长减半）从上一级方案出发重新求解并给出上界，"
             "观察本方案与上界随瞄准分辨率的收敛——当候选网格达到瞄准控制的指令分辨率时，证书即覆盖实际可执行的全部方案。"
             "三级（21 / 65 / 225 个候选点）约需 4 分钟。")
    inputs = json.loads((Path(res["run_dir"]) / "run.json").read_text(encoding="utf-8"))["arguments"]
    case = res_case(res)
    span = st.number_input("加密搜索的最大方位偏移 (°)", min_value=0., max_value=89.,
                           value=float(min(89., max(map(abs, case.aps.azimuth_offsets_deg or [0.])))), key="refine_az_span")
    _job_button("refine", "运行加密收敛分析", wf.task_aps_refinement, inputs["time"], azimuth_span=span,
                completed_case=load_case(Path(res["run_dir"]) / "inputs_case.yaml"), dni=inputs.get("dni"),
                forecast_dni_map=inputs.get("forecast_dni_map"), dni_map=inputs.get("dni_map"),
                dni_source=inputs.get("dni_source", "site"), progress=True)
    _job_error("refine")
    ref = st.session_state.get("res_refine")
    if ref:
        lv = ref["summary"]["levels"]
        a, b = st.columns([1.3, 1])
        with a:
            _chart(refinement_chart(lv), "refine_chart")
        with b:
            st.dataframe(pd.DataFrame({
                "候选网格": [f"{r['n_azimuth']}×{r['n_height']}" for r in lv],
                "方位步长 (°)": [r["azimuth_step_deg"] for r in lv], "高度步长 (m)": [r["height_step_m"] for r in lv],
                "本方案 (MW)": [_format_number(r.get("objective_found_mw"), 4) for r in lv],
                "上界 (MW)": [round(r["upper_bound_mw"], 4) for r in lv], "差距": [_pct(r["gap"], 3) for r in lv],
                "二维 CV": [r["cv_2d_H"] for r in lv]}), hide_index=True)
            if len(lv) > 1 and lv[0].get("objective_found_mw") and lv[-1].get("objective_found_mw") is not None:
                st.caption(f"最细网格的方案比默认网格提高 {100 * (lv[-1]['objective_found_mw'] / lv[0]['objective_found_mw'] - 1):+.2f}%；"
                           f"上界逐级增量 " + " → ".join(f"{lv[i + 1]['upper_bound_mw'] - lv[i]['upper_bound_mw']:+.3f}"
                                                   for i in range(len(lv) - 1)) + " MW。")


def _full_field_flux(case, snap, chk: dict | None) -> None:
    """The receiver as the whole field heats it: every active mirror's spot superposed (no markers), with the
    uniformity numbers, the panels' peaks against their limits and powers, and the flux profiles."""
    from cspaps.gui_plots import panel_flux_bars, tradeoff_flux_map, tradeoff_profiles
    from cspaps.receiver import panel_bounds, panel_flux_table

    grid = snap.grid
    flux = {"lambdas": np.array([0.0]), "azimuth_deg": grid.azimuth_deg, "z_m": grid.z,
            "incident_kw_m2": (snap.flux / 1e3)[None], "absorbed_kw_m2": (snap.absorbed_flux / 1e3)[None],
            "limit_kw_m2": grid.to_map(grid.limit) / 1e3, "panel": grid.to_map(grid.panel) + 1,
            "panel_edges_deg": np.array([a0 for a0, _ in panel_bounds(case.receiver)], float)}
    on = int(np.sum(snap.active))
    fs = snap.flux_stats()
    _section(None, f"全场叠加热流：全部 {on:,} 面工作镜" + (f"（另有 {snap.n - on:,} 面散焦）" if snap.n > on else ""),
             f"吸热器展开图上每个格子的热流 = 所有工作镜的光斑在这里叠加的结果（评价网格 {grid.azimuth_deg.size} × "
             f"{grid.z.size}）。这张图用来看整体是否均匀；峰值与热点以细网格复核为准。")
    peak = (chk or {}).get("peak_flux_kw_m2")
    st.caption(f"吸收功率 {snap.p_absorbed / 1e6:,.2f} MW · 平均入射热流 {fs['mean_flux_kw_m2']:.0f} kW/m² · "
               f"评价网格峰值 {fs['peak_flux_kw_m2']:.0f} kW/m²"
               + (f" · 细网格复核峰值 {peak:.0f} kW/m²" if peak is not None else "")
               + f" · 二维 CV {fs['cv_2d']:.3f} · 周向 CV {fs['cv_circumferential']:.3f} · 高度 CV {fs['cv_height']:.3f}"
               "（CV 越小越均匀）")
    h = (chk or {}).get("hotspot") or {}
    row = {"hotspot_azimuth_deg": h.get("azimuth_deg"), "hotspot_z_m": h.get("z_m")} if h else None
    a, b = st.columns([1.5, 1])
    with a:
        _chart(tradeoff_flux_map(flux, 0, row, height=420), "s_full_flux")
    with b:
        _chart(panel_flux_bars(panel_flux_table(case.receiver, grid, snap.flux), height=420), "s_full_panels")
    _chart(tradeoff_profiles(flux, 0, labels=["本方案"]), "s_full_profiles")




def _aims_table(res: dict) -> pd.DataFrame:
    key = ("aims_table", str(res["files"]["aims_csv"]))
    cache = st.session_state.setdefault("_aims_cache", {})
    if key not in cache:
        cache.clear()
        cache[key] = pd.read_csv(res["files"]["aims_csv"])
    return cache[key]


def _initial_arrays(res: dict):
    aims = _aims_table(res)
    if "initial_aim_z" not in aims:
        return None
    return (aims["initial_aim_azimuth_deg"].to_numpy(float), aims["initial_aim_z"].to_numpy(float),
            aims["initial_active"].to_numpy(bool))


def _take_selection(event, ids) -> None:
    """A click on a mirror of a field map selects it for the inspector (once per new selection)."""
    try:
        points = event["selection"]["points"] if event else []
    except (KeyError, TypeError):
        points = []
    sig = repr([(p.get("curve_number"), p.get("point_index")) for p in points])
    if not points or st.session_state.get("_insp_sig") == sig:
        return
    st.session_state["_insp_sig"] = sig
    cd = points[0].get("customdata")
    if isinstance(cd, (list, tuple)):
        cd = cd[0] if cd else None
    if cd is not None and int(cd) in set(np.asarray(ids).tolist()):
        st.session_state["insp_id"] = int(cd)


def _inspected_index(fld, default: int) -> int:
    ids = np.asarray(fld.ids)
    want = st.session_state.get("insp_id")
    k = np.flatnonzero(ids == want) if want is not None else np.zeros(0, int)
    return int(k[0]) if k.size else int(default)


def _mirror_inspector(case, res: dict) -> None:
    """Pick a mirror (click on the map, its ID, or a quick pick) and see its light path in 3-D and its numbers."""
    from cspaps.gui_plots import mirror_closeup_3d, mirror_factor_chart, mirror_path_3d, mirror_spot_map
    from cspaps.simulate import mirror_detail, occlusion_detail

    snap, fld = res["snapshot"], res["field"]
    ids = np.asarray(fld.ids)
    initial = _initial_arrays(res)
    eta = snap.eta_total
    on = np.asarray(snap.active, bool)
    lit = on & (snap.power["sun"] > 0)
    dist = np.hypot(fld.xyz[:, 0] - case.receiver.center[0], fld.xyz[:, 1] - case.receiver.center[1])
    picks = {"效率最高": np.where(lit, eta, -np.inf).argmax(), "效率最低": np.where(lit, eta, np.inf).argmin(),
             "送达功率最大": snap.power["intercept"].argmax(), "离塔最远": dist.argmax(), "离塔最近": dist.argmin()}
    if initial is not None:
        shift = _aims_table(res)["aim_shift_m"].to_numpy(float)
        picks["移动最大"] = int(np.where(on & initial[2], shift, -1).argmax())
    _section(None, "单镜详情：点一面镜，看它的光路和工作数据",
             "在左边镜场图上点任意一面镜（或输入编号、用快捷按钮），右边画出这面镜的三维光路："
             "太阳光 → 镜面（按实际法向摆放）→ 反射光束与 2σ 包络 → 吸热器上的光斑；"
             + ("有初始状态时同时画出初始瞄准点和移动。" if initial is not None else "") +
             "下面列出它的效率链、功率、光斑与姿态，并与全场平均比较。")
    i = _inspected_index(fld, picks["送达功率最大"])
    left, right = st.columns([1, 1.6])
    with left:
        b = st.columns(3)
        for j, (label, k) in enumerate(picks.items()):
            if b[j % 3].button(label, key=f"insp_pick_{j}", width="stretch"):
                st.session_state["insp_id"] = int(ids[int(k)])
                st.rerun()
        typed = st.number_input("镜子 ID", value=int(ids[i]), step=1, help="输入编号后回车；也可以直接点下面镜场图上的镜子。")
        if int(typed) != int(ids[i]) and int(typed) in set(ids.tolist()):
            st.session_state["insp_id"] = int(typed)
            st.rerun()
        fig = field_map(case, fld.xyz, fld.ids, values=eta, label="光学效率", colorscale="Viridis", selected=int(ids[i]),
                        title="点一面镜查看详情（颜色 = 光学效率）", inactive=~on)
        fig.update_layout(height=470, clickmode="event+select")
        ev = _chart(fig, "insp_map", on_select="rerun", selection_mode="points")
        _take_selection(ev, ids)
    d = mirror_detail(case, snap, fld.xyz, i, initial)
    occ = occlusion_detail(case, snap, fld.xyz, i)
    with right:
        view = st.radio("视图", ["全光路（太阳 → 镜面 → 吸热器）", "镜面近景（阴影与遮挡）"], horizontal=True,
                        key="insp_view", label_visibility="collapsed")
        if view.startswith("全光路"):
            _chart(mirror_path_3d(case, d, fld.xyz, snap.grid, snap.flux, mirror_id=int(ids[i]), height=600,
                                  title=f"镜 {int(ids[i])} 的光路 · 真实比例 · 视线垂直于入射面"), "insp_3d")
        else:
            _chart(mirror_closeup_3d(case, d, occ, fld.xyz, mirror_id=int(ids[i]), height=600,
                                     title=f"镜 {int(ids[i])} 近景 · 相邻镜子按各自瞄准点摆放"), "insp_close")
        lost = occ["lost_shading"] + occ["lost_blocking"]
        st.caption(f"镜面上 {occ['n_points']} 个采样点：被相邻镜子或塔挡住阳光 {occ['lost_shading']:.0%}，"
                   f"反射光被相邻镜子挡住 {occ['lost_blocking']:.0%}（合计损失 {lost:.0%}）；"
                   f"给它投阴影的镜子 {len(occ['shaders'])} 面、挡它反射光的镜子 {len(occ['blockers'])} 面。"
                   f"求解时每面镜用 {case.shading.n_points}×{case.shading.n_points} 个点，阴影×遮挡 = "
                   f"{d['eta']['shading'] * d['eta']['blocking']:.3f}。"
                   + ("单面镜的数值随采样点数会有出入（同一套射线测试，点更密就更准；全场平均差得很少），"
                      "需要更准时可在“参数设置 → 阴影与遮挡”加密每边采样点数。"
                      if abs((1 - d['eta']['shading'] * d['eta']['blocking']) - lost) > 0.05 else ""))
    rank = d["rank"]
    ini = d.get("initial")
    _kpis([
        ("光学效率（利用率）", f"{d['eta_total']:.3f}", "",
         f"全场平均 {d['field_mean_total']:.3f}" + (f" · 高于 {rank:.0%} 的工作镜" if rank is not None else "")
         + (f" · 塔影遮挡 {d['tower_fraction']:.0%}" if d["tower_fraction"] > 0 else ""),
         "good" if d["eta_total"] >= d["field_mean_total"] else "warn"),
        ("送达吸热器", f"{d['power_w']['intercept'] / 1e3:.1f}", "kW",
         f"吸收 {d['absorbed_w'] / 1e3:.1f} kW · 占全场 {1000 * d['share']:.2f}‰"),
        ("瞄准点", f"{d['aim_azimuth_deg']:.1f}° / {d['aim_z']:.2f} m", "",
         f"第 {d['panel']} 管屏 · " + ("工作" if d["active"] else "散焦"), "" if d["active"] else "bad"),
        ("光斑（2σ）", f"{d['spot_width_m']:.1f} × {d['spot_height_m']:.1f}", "m",
         f"σ {d['sigma_m']:.2f} m · 斜距 {d['slant_m']:.0f} m"),
        ("相对初始状态", f"{ini['shift_m']:.2f}" if ini else "—", "m" if ini else "",
         f"镜面转 {ini['rotation_deg']:.2f}° · 初始 {ini['aim_azimuth_deg']:.1f}° / {ini['aim_z']:.2f} m" if ini else "本次没有初始状态"),
    ])
    a, b = st.columns([1, 1])
    with a:
        st.markdown("**效率链：本镜（柱）与全场平均（竖线）**")
        _chart(mirror_factor_chart(d, height=300), "insp_factors")
        worst = min(FACTOR_ZH, key=lambda k: d["eta"][k] - d["field_mean"][k])
        best = max(FACTOR_ZH, key=lambda k: d["eta"][k] - d["field_mean"][k])
        st.caption(f"比全场平均差得最多的是{FACTOR_ZH[worst]}（{d['eta'][worst]:.3f} 对 {d['field_mean'][worst]:.3f}），"
                   f"好得最多的是{FACTOR_ZH[best]}（{d['eta'][best]:.3f} 对 {d['field_mean'][best]:.3f}）。")
    with b:
        st.markdown("**光斑在吸热器上的位置（底图 = 全场叠加热流）**")
        _chart(mirror_spot_map(case, snap.grid, snap.flux, d, height=330), "insp_spot")
    p = d["power_w"]
    rows = [("位置 x / y / z", f"{d['xyz'][0]:.2f} / {d['xyz'][1]:.2f} / {d['xyz'][2]:.2f} m"),
            ("离塔距离 · 方位", f"{d['distance_m']:.1f} m · {d['bearing_deg']:.0f}°（{_compass_zh(d['bearing_deg'])}）"),
            ("DNI", f"{d['dni_w_m2']:.0f} W/m²"),
            ("镜面法向", f"方位 {d['normal_azimuth_deg']:.1f}° · 仰角 {d['normal_elevation_deg']:.1f}°"),
            ("太阳入射角", f"{d['incidence_deg']:.2f}°（余弦 {d['eta']['cosine']:.4f}）"),
            ("塔影遮挡", f"{d['tower_fraction']:.0%}"),
            ("功率链 (kW)", " → ".join(f"{STAGE_ZH.get(k, k)} {p[k] / 1e3:.1f}" for k in STAGES)),
            ("吸收率", f"{d['alpha']:.3f}（吸收 {d['absorbed_w'] / 1e3:.2f} kW）"),
            ("光斑入射角（吸热面）", f"{d['spot_incidence_deg']:.1f}°")]
    if ini:
        rows += [("初始瞄准点", f"{ini['aim_azimuth_deg']:.2f}° / {ini['aim_z']:.2f} m（{'工作' if ini['active'] else '散焦'}）"),
                 ("瞄准点移动 · 镜面转角", f"{ini['shift_m']:.3f} m · {ini['rotation_deg']:.3f}°")]
    st.markdown('<div class="cs-spec">' + "".join(f'<div class="r"><span>{escape(k)}</span><b>{escape(v)}</b></div>'
                                                 for k, v in rows) + "</div>", unsafe_allow_html=True)


FACTOR_ZH = {"cosine": "余弦", "reflectivity": "反射×清洁", "shading": "阴影", "blocking": "遮挡", "attenuation": "大气衰减",
             "intercept": "截断"}
STAGE_ZH = {"sun": "镜面入射", "cosine": "余弦后", "reflectivity": "反射后", "shading": "阴影后", "blocking": "遮挡后",
            "attenuation": "大气后", "intercept": "送达"}


def _compass_zh(bearing: float) -> str:
    names = ["北", "东北", "东", "东南", "南", "西南", "西", "西北"]
    return names[int(((bearing % 360.0) + 22.5) // 45) % 8]


def _field_efficiency(case, res: dict) -> None:
    """Field map coloured by the optical efficiency or one of its factors, and where the differences come from."""
    snap, fld = res["snapshot"], res["field"]
    _section(None, "镜场与效率：每面镜的光学效率（利用率）从哪里来",
             "光学效率 = 送达吸热器的功率 ÷ 镜面接收的太阳功率（DNI × 镜面积）"
             " = 余弦 × 反射率×清洁度 × 阴影 × 遮挡 × 大气衰减 × 截断。选一项着色看它在镜场上的分布；点一面镜可在“单镜详情”看它的光路。")
    eta = snap.eta
    opts = {"光学效率（利用率）": (snap.eta_total, "光学效率", "Viridis"), "余弦效率": (eta["cosine"], "余弦", "Viridis"),
            "阴影 × 遮挡": (eta["shading"] * eta["blocking"], "阴影×遮挡", "Viridis"),
            "大气衰减": (eta["attenuation"], "大气衰减", "Viridis"), "截断效率": (eta["intercept"], "截断", "Viridis"),
            "DNI": (snap.dni, "DNI (W/m²)", "Blues"), "瞄准高度": (snap.aim_z, "瞄准高度 z (m)", "RdBu")}
    initial = _initial_arrays(res)
    if initial is not None:
        opts["瞄准点移动"] = (_aims_table(res)["aim_shift_m"].to_numpy(float), "移动 (m)", "Magma")
    pick = st.radio("着色", list(opts), horizontal=True, key="s_field_color")
    vals, label, scale = opts[pick]
    on = np.asarray(snap.active, bool)
    v = np.where(on | (pick in ("DNI", "瞄准高度", "瞄准点移动")), vals, np.nan)
    sel = st.session_state.get("insp_id")
    fig = field_map(case, fld.xyz, fld.ids, values=v, label=label, colorscale=scale,
                    title=f"镜场 · 按{pick}着色（× 为散焦镜面）", inactive=~on, selected=sel,
                    sun_angles=(snap.sun_elevation, snap.sun_azimuth), shadow_fraction=snap.tower_fraction)
    ev = _chart(fig, "s_field", on_select="rerun", selection_mode="points")
    _take_selection(ev, fld.ids)
    if snap.tower_fraction is not None and snap.tower_fraction.any():
        st.caption(f"紫色区域为塔影在镜轴高度处的投影。全遮挡且保持瞄准 {sum(snap.active & (snap.tower_fraction == 1))} 面，"
                   f"部分遮挡 {sum((snap.tower_fraction > 0) & (snap.tower_fraction < 1))} 面。悬停可查看逐镜遮挡比例。")
    _efficiency_breakdown(case, snap, fld)


def _efficiency_breakdown(case, snap, fld) -> None:
    """Mean of every efficiency factor by distance band and by compass side, with the reason in words."""
    on = np.asarray(snap.active, bool) & (snap.power["sun"] > 0)
    if on.sum() < 10:
        return
    rec = case.receiver
    dx, dy = fld.xyz[:, 0] - rec.center[0], fld.xyz[:, 1] - rec.center[1]
    dist = np.hypot(dx, dy)
    bearing = np.degrees(np.arctan2(dx, dy)) % 360.0
    varies = [k for k in FACTOR_ZH if np.ptp(snap.eta[k][on]) > 1e-9]  # reflectivity x cleanliness is one number
    eta = {k: snap.eta[k] for k in varies}
    total = snap.eta_total

    def row(mask, name):
        return {"分组": name, "镜数": int(mask.sum()), **{FACTOR_ZH[k]: round(float(eta[k][mask].mean()), 3) for k in varies},
                "光学效率": round(float(total[mask].mean()), 3)}

    edges = np.unique(np.round(np.quantile(dist[on], np.linspace(0, 1, 6)), 0))
    by_dist = [row(on & (dist >= a) & (dist <= b), f"{a:.0f}–{b:.0f} m") for a, b in zip(edges[:-1], edges[1:])]
    sector = (((bearing + 22.5) // 45) % 8).astype(int)
    names = ["北", "东北", "东", "东南", "南", "西南", "西", "西北"]
    by_side = [row(on & (sector == s), f"{names[s]}侧") for s in range(8) if (on & (sector == s)).sum()]
    near = on & (dist <= np.quantile(dist[on], 1 / 3))
    far = on & (dist >= np.quantile(dist[on], 2 / 3))
    beat = float((total[far] > np.median(total[near])).mean()) if far.any() and near.any() else 0.0
    cos_side = {r["分组"]: r.get("余弦", 1.0) for r in by_side}
    best_cos, worst_cos = max(cos_side, key=cos_side.get), min(cos_side, key=cos_side.get)
    sun_az = snap.sun_azimuth % 360.0
    parts = [f"此刻太阳在方位 {sun_az:.0f}°（{_compass_zh(sun_az)}）、高度角 {snap.sun_elevation:.0f}°。"
             f"余弦效率取决于镜子相对塔和太阳的方位，而不是距离：{best_cos}最高（{cos_side[best_cos]:.3f}），"
             f"{worst_cos}最低（{cos_side[worst_cos]:.3f}）。"]
    if "attenuation" in varies:
        att = [r["大气衰减"] for r in by_dist]
        parts.append(f"离塔越远大气衰减越多（近 {att[0]:.3f} → 远 {att[-1]:.3f}）")
    if "intercept" in varies:
        icp = [r["截断"] for r in by_dist]
        parts.append(f"，截断随光斑大小变化（各距离段 {min(icp):.3f}–{max(icp):.3f}）")
    parts.append("。")
    for key, word in (("blocking", "遮挡"), ("shading", "阴影")):
        if key in varies:
            vals = [r[FACTOR_ZH[key]] for r in by_dist]
            if max(vals) - min(vals) > 0.01:
                mono = all(a >= b for a, b in zip(vals, vals[1:])) or all(a <= b for a, b in zip(vals, vals[1:]))
                parts.append(f"{word}由局部镜距、太阳高度和瞄准高度决定，各距离段在 {min(vals):.3f}–{max(vals):.3f} 之间"
                             + ("。" if mono else "，并不随距离单调变化。"))
    # the best outer side against the worst inner side: what makes "far but better" visible
    side_of = lambda mask: {names[s_]: float(total[mask & (sector == s_)].mean())  # noqa: E731
                            for s_ in range(8) if (mask & (sector == s_)).sum() >= 5}
    outer, inner = side_of(far), side_of(near)
    if outer and inner:
        o_best, i_worst = max(outer, key=outer.get), min(inner, key=inner.get)
        if outer[o_best] > inner[i_worst]:
            parts.append(f"外圈{o_best}侧的镜子平均 {outer[o_best]:.3f}，高于内圈{i_worst}侧的 {inner[i_worst]:.3f}。")
    parts.append(f"外圈三分之一的镜子里有 {beat:.0%} 比内圈三分之一的中位数还高"
                 + ("——这是几何关系，不是计算错误。" if beat >= 0.05 else
                    "；此刻距离带来的大气与遮挡损失占上风，太阳偏低、方位差别大时这个比例更高。")
                 + "下表是各距离段、各方位的平均值；在“单镜详情”的镜面近景里能看到具体是哪几面相邻镜子挡住了它。")
    _callout("info", "为什么有些远处的镜子效率反而更高", "".join(parts))
    a, b = st.columns(2)
    with a:
        st.markdown("**按离塔距离（各段镜数相同）**")
        st.dataframe(pd.DataFrame(by_dist), hide_index=True)
    with b:
        st.markdown("**按镜子所在方位**")
        st.dataframe(pd.DataFrame(by_side), hide_index=True)


def _moves_tab(case, res: dict) -> None:
    """Where the plan started, how far every mirror moved, and the flux before / after."""
    import plotly.graph_objects as go

    s, snap, fld = res["summary"], res["snapshot"], res["field"]
    init, moves = s.get("initial_state"), s.get("moves")
    if not init or not moves:
        st.info("本次没有初始状态：方案从零开始（初始瞄准方案选了“不设初始状态”，或用了中心瞄准）。"
                "上传当前运行的瞄准方案，或在第 2 步选“均布瞄准”或“全部瞄中心”，就能看到每面镜的移动。")
        return
    src = _initial_label(init)
    _section(None, f"初始状态：{src}",
             "方案从这个状态出发，镜子离开初始瞄准点要付移动代价；设了移动上限时，超过上限的瞄准点不可选（硬约束）。")
    lim = []
    if moves["max_aim_shift_m"] > 0:
        lim.append(f"瞄准点 ≤ {moves['max_aim_shift_m']:g} m")
    if moves["max_rotation_deg_limit"] > 0:
        lim.append(f"镜面转角 ≤ {moves['max_rotation_deg_limit']:g}°")
    dp = s["absorbed_power_mw"] - init["absorbed_power_mw"]
    _kpis([
        ("移动的镜子", f"{moves['n_moved']:,}", "面", f"共 {moves['n_mirrors']:,} 面 · 移动 > {moves['moved_tol_m']:g} m 才计"
         + (f" · 新散焦 {moves['n_switched_off']} 面" if moves["n_switched_off"] else "")),
        ("瞄准点移动", f"{moves['mean_shift_m']:.2f}", "m", f"平均 · 95% 分位 {moves['p95_shift_m']:.2f} m · 最大 {moves['max_shift_m']:.2f} m"),
        ("镜面转角", f"{moves['mean_rotation_deg']:.3f}", "°", f"平均 · 95% 分位 {moves['p95_rotation_deg']:.3f}° · 最大 {moves['max_rotation_deg']:.3f}°"
         + (f" · 最长转动 {moves['max_slew_time_s']:.0f} s" if "max_slew_time_s" in moves else "")),
        ("移动约束", "满足" if moves["within_limits"] else f"{moves['n_outside_limits']} 面超限",
         "", "；".join(lim) if lim else f"未设上限 · 移动代价 {moves['move_penalty_per_m']:g} / m",
         "good" if moves["within_limits"] else "bad"),
        ("吸收功率变化", f"{dp:+.2f}", "MW", f"初始 {init['absorbed_power_mw']:.2f} → 本方案 {s['absorbed_power_mw']:.2f} MW"),
    ])
    st.caption(f"初始状态：峰值 {init['peak_flux_kw_m2']:.0f} kW/m²（评价网格）· 二维 CV {init['cv_2d']:.3f} · "
               f"高度 CV {init['cv_height']:.3f}；本方案：峰值 {s['peak_flux_kw_m2']:.0f} kW/m² · 二维 CV {s['cv_2d']:.3f} · "
               f"高度 CV {s['cv_height']:.3f}。")
    snap0 = res.get("initial_snapshot")
    if snap0 is not None:
        zmax = float(max(snap0.flux.max(), snap.flux.max())) / 1e3
        a, b = st.columns(2)
        with a:
            _chart(receiver_map(case, snap0.grid, snap0.flux, f"初始状态（{src}）的热流", zmax=zmax, height=360), "mv_flux0")
        with b:
            _chart(receiver_map(case, snap.grid, snap.flux, "本方案的热流（同一色标）", zmax=zmax, height=360), "mv_flux1")
    initial = _initial_arrays(res)
    shift = _aims_table(res)["aim_shift_m"].to_numpy(float)
    a, b = st.columns([1.3, 1])
    with a:
        _chart(receiver_aims_map(case, snap.grid, snap.flux, snap.aim_azimuth, snap.aim_z, snap.active, fld.ids,
                                 shift, "移动 (m)", prev=initial, height=420,
                                 title="瞄准点：本方案（点，按移动距离着色）与自初始状态的移动（线）"), "mv_aims")
    with b:
        both = np.asarray(snap.active, bool) & initial[2]
        fig = go.Figure(go.Histogram(x=shift[both], nbinsx=40, marker_color="#14806f"))
        fig.update_layout(height=420, margin=dict(l=10, r=10, t=40, b=10), title="瞄准点移动距离的分布",
                          xaxis_title="移动 (m)", yaxis_title="镜数", template="plotly_white", bargap=0.05)
        _chart(fig, "mv_hist")


# The initial aim plans offered on the aim page: name, and what the lambda = 0 plan looks like from it.
INITIAL_AIM_GUIDE = {
    "spread": ("均布瞄准（推荐）",
               "λ = 0 时热流铺满整个高度，峰值最低、最均匀。瞄中心时被前排挡住的镜子会自己移到更好的高度，"
               "热斑出现在它们聚集的地方（遮挡重的镜场常在上部），但离上限很远。"),
    "center": ("全部瞄中心",
               "λ = 0 时热斑在吸热器中部。所有镜子先瞄中部，中部热流用到允许上限后，放不下的、或瞄别处明显更好的镜子才移开；"
               "λ 越大越向上下展开。峰值高、离上限的余量小。"),
    "none": ("不设初始状态（纯功率）",
             "每面镜各取单镜功率最高的瞄准点，功率最高（一般只比前两种多 1% 以内）；热流集中在单镜效率最好的高度"
             "（遮挡重的镜场在上部）。移动代价和移动上限都不起作用。"),
    "kfactor": ("瞄准因子（上下两条带）", "按光斑大小把镜子分到上下两条带（旧方法，保留作对照）。"),
}


def _initial_label(init: dict | None) -> str:
    """Name of the initial state a result started from (summary["initial_state"])."""
    if not init:
        return INITIAL_AIM_GUIDE["none"][0]
    src = init.get("source")
    if src == "working_state":
        return "上传的运行方案"
    return INITIAL_AIM_GUIDE.get(src, (str(src),))[0].replace("（推荐）", "")


def _initial_aim_explainer() -> None:
    with st.expander("三种初始方案有什么不同？怎么选"):
        st.markdown(
            "**为什么初始方案会改变 λ = 0 的结果。** 同一时刻，镜子按“瞄哪个高度”分成两类：\n\n"
            "- **对高度敏感的镜子**：瞄中心时反射光被前排镜子挡住一部分，瞄高一两档就越过去了，单镜功率多 5%–20%。"
            "不管选哪种初始方案，它们都会移到更好的高度。\n"
            "- **瞄哪儿都差不多的镜子**：各高度相差不到 2%，通常占大多数。挪一档要付的移动代价比它们能多得的功率还大，"
            "所以它们留在初始方案给的位置。\n\n"
            "三种方案的总功率一般相差不到 1%，差别在**热流分布**：后一类镜子放在哪，决定了峰值、均匀度和热斑位置。"
            "λ = 0 只追求功率，对这件事几乎“无所谓”，所以由初始方案决定；λ > 0 时均匀度项会继续把热流摊开。")
        st.markdown(
            "| | 均布瞄准（推荐） | 全部瞄中心 | 不设初始状态 |\n|---|---|---|---|\n"
            "| 初始怎么瞄 | 按允许热流把镜子平均分到各个高度，光斑不出界 | 全部瞄吸热器中部 | 没有初始方案，各镜自选 |\n"
            "| λ = 0 的热流 | 铺满高度 | 集中在中部 | 集中在单镜效率最好的高度 |\n"
            "| 峰值离上限 | 最远 | 最近（用到上限） | 中间，取决于镜场 |\n"
            "| 热斑位置 | 高度敏感镜聚集处（遮挡重时偏上） | 中部 | 单镜效率最好处（遮挡重时偏上） |\n"
            "| 吸收功率 | 基准 | 与均布几乎相同 | 最高，一般多不到 1% |\n"
            "| 适合 | 默认：要余量、要均匀 | 要求热斑在中部，λ 从中部向外展开 | 看纯功率上限，作对照 |")
        st.caption("例：阿克塞现场 11,960 面镜，2026-06-18 12:30，λ = 0。均布 373.4 MW、峰值 456 kW/m²（167 m）、CV 0.72；"
                   "全部瞄中心 373.3 MW、950 kW/m²（152 m，上限 1000 留 5% 余量）、CV 1.42；"
                   "不设初始状态 375.3 MW、861 kW/m²（167 m）、CV 1.30。")
        st.markdown("热斑位置本身只有在各处允许热流不同时才有物理意义。若吸热器某些高度或管屏的允许热流更低（例如出口段盐温高），"
                    "把它写进“参数设置 → 集热器与管屏”的**允许通量的高度分布系数**或**各管屏允许通量**，优化会自己避开那里，"
                    "比靠初始方案摆位置更可靠。")


def _initial_aim_choice(case) -> None:
    """The initial aim plan: three choices, each with what lambda = 0 looks like, written back to the case dict."""
    data = st.session_state["case_dict"]
    ver = st.session_state["ver"]
    aps_d = data.setdefault("aps", {})
    default = _defaults().aps.initial_aim
    cur = aps_d.get("initial_aim", default)
    opts = ["spread", "center", "none"] + (["kfactor"] if cur == "kfactor" else [])
    pick = st.radio(LABELS.get("aps.initial_aim", "初始瞄准方案"), opts, index=opts.index(cur) if cur in opts else 0,
                    format_func=lambda k: INITIAL_AIM_GUIDE[k][0], captions=[INITIAL_AIM_GUIDE[k][1] for k in opts],
                    key=f"{ver}:aps.initial_aim", help=HELP["aps.initial_aim"])
    if "initial_aim" in aps_d or pick != default:
        aps_d["initial_aim"] = pick
    _initial_aim_explainer()


def _initial_state_inputs(case):
    """Card 2 of the aim page: where the plan starts (working state or generated initial plan) and what
    moving a mirror away from it costs / is allowed. Returns the uploaded working state (or None)."""
    _section(2, "初始状态与镜面移动",
             "方案从一个初始瞄准状态出发：镜子离开初始瞄准点要付“移动代价”，还可以设移动上限作为硬约束。"
             "有镜场正在执行的方案就上传它；没有时，从下面三种初始方案里选一种。它决定 λ = 0 时热流的样子，"
             "λ 越大，均匀度项越把热流摊开。")
    up_prev = st.file_uploader("当前运行的瞄准方案（可选，CSV：id, aim_azimuth_deg, aim_z[, active]）", type=["csv"],
                               key="s_prev", help="镜场正在执行的瞄准方案，按定日镜 ID 匹配。本程序导出的“逐镜瞄准方案 CSV”可直接用。"
                                                  "上传后以它为初始状态，下面的移动代价和移动上限都相对它计算。")
    if up_prev is None:
        _initial_aim_choice(case)
    else:
        st.caption("以上传的运行方案为初始状态（覆盖“初始瞄准方案”的设置）。结果页会列出每面镜的移动距离和镜面转角。")
    _fields("aps", ["move_penalty_per_m", "max_aim_shift_m", "max_rotation_deg"], n_cols=3)
    if case is not None and case.aps.move_penalty_per_m > 0:
        mu = case.aps.move_penalty_per_m
        span = 0.5 * case.receiver.height * case.aps.height_span
        st.caption(f"移动代价 {mu:g}：瞄准点每移动 1 m，该镜要多换来 {100 * mu:.2g}% 的功率才值得动；"
                   f"从中心移到最高候选点（{span:.1f} m）要多 {100 * mu * span:.2g}%。")
    return up_prev


def _pareto_section(case, stamp: str, dni_src: str, up_now, up_prev=None) -> None:
    with _card("pareto"):
        _section(4, "功率–均匀度权衡曲线",
                 "同一时刻、同一 DNI 分布下扫描均匀度权重 λ。每个点都从同一个初始状态出发、对移动计同样的代价，"
                 "经过细网格通量复核并带最优性差距，可用于选择合适的 λ。")
        c1, c2 = st.columns([2, 1])
        lam_txt = c1.text_input("λ 序列（逗号分隔）", "0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0", key="pareto_lams")
        try:
            lambdas = [float(v) for v in lam_txt.replace("，", ",").split(",") if v.strip()]
        except ValueError:
            st.error("λ 序列格式错误")
            return
        with c2:
            _job_button("pareto", "计算权衡曲线", wf.task_pareto, stamp, lambdas=lambdas,
                        blockers=["请上传当前镜场 DNI 分布"] if dni_src == "upload" and up_now is None else None,
                        dni_map=_save_upload(up_now) if (dni_src == "upload" and up_now) else None,
                        prev_aims=_save_upload(up_prev) if up_prev else None,
                        dni_source="cloud" if dni_src == "cloud" else "site", progress=True)
        _job_error("pareto")
        res = st.session_state.get("res_pareto")
        if res is None:
            return
        _capture_chart_run(res)
        rows = res["summary"]["curve"]
        init = res["summary"].get("initial_state")
        st.caption(f"本次初始方案：{_initial_label(init)}。λ = 0 时热流的样子主要由初始方案决定（见第 2 步"
                   "“三种初始方案有什么不同”），λ 越大，均匀度项越把热流摊开。")
        sel = case.uniformity.weight if case and case.uniformity.enabled and case.uniformity.mode == "weighted" else None
        a, b = st.columns([1.5, 1])
        with a:
            _chart(pareto_chart(rows, sel), "pareto_chart")
        with b:
            df = pd.DataFrame(rows)
            view = pd.DataFrame({"λ": df["lambda"], "吸收功率 (MW)": df["power_abs_mw"].round(3),
                                 "二维 CV": df["cv_2d"].round(4),
                                 "峰值 (kW/m²)": df["peak_flux_kw_m2"].round(0) if "peak_flux_kw_m2" in df else None,
                                 "差距": df["gap"].map(lambda g: _pct(g, 2)) if "gap" in df else "—"})
            st.dataframe(view, hide_index=True)
            p0 = rows[0]["power_abs_mw"] if rows else None
            top = max(rows[1:], key=lambda r: r["power_abs_mw"]) if len(rows) > 1 else None
            if p0 is not None and rows[0]["lambda"] == 0 and top and top["power_abs_mw"] > p0 * 1.005:
                _callout("warn", "λ = 0 的功率不是最高",
                         f"λ = {top['lambda']:g} 的吸收功率 {top['power_abs_mw']:.1f} MW 高于 λ = 0 的 {p0:.1f} MW。"
                         "λ = 0 只追求功率，按理应是曲线上功率最高的点，说明这一点的求解没有找到好方案。"
                         "请保存这次的运行记录并反馈；可以先换一个初始方案或时刻重新计算。")
            if p0 and len(rows) > 1:
                best = min(rows, key=lambda r: r["cv_2d"])
                st.caption(f"从 λ = {rows[0]['lambda']:g} 到 λ = {best['lambda']:g}：CV {rows[0]['cv_2d']:.3f} → "
                           f"{best['cv_2d']:.3f}，吸收功率 {100 * (best['power_abs_mw'] / p0 - 1):+.1f}%。")
        _pareto_flux(res, rows, sel)


def _pareto_flux(res: dict, rows: list[dict], sel) -> None:
    """The receiver of every plan on the trade-off curve: panel heat-flux maps, per-panel peaks and powers."""
    from cspaps.gui_plots import panel_flux_bars, tradeoff_flux_grid, tradeoff_flux_map, tradeoff_profiles

    flux = res.get("flux")
    if flux is None:
        st.caption("这份结果没有吸热器热流分布（旧版本算的），重新计算一次即可看到各管屏的热流。")
        return
    from cspaps.gui_plots import FLUX_MODES

    _section(None, "吸热器管屏热流分布",
             "每个 λ 的方案在吸热器展开图上的入射热流（横轴为周向方位，虚线为管屏分界）。所有 λ 用同一个色标，"
             "颜色差别就是热流差别。λ 越大热流越摊平：峰值降低、各管屏之间更接近，吸收功率略减。")
    lams = [float(v) for v in flux["lambdas"]]
    row_box = st.container(key="tradeoff_row")  # the colour option sits beside the maps (narrow column allowed)
    g, opt = row_box.columns([5, 1.35])
    with opt:
        mode = st.radio("色标", list(FLUX_MODES), format_func=FLUX_MODES.get, key="pareto_scale",
                        help="多个 λ 对比时统一色标。0 – 最大：真实大小；增强对比：从受光区的低值拉到最大值，"
                             "仍是同一色标；差值：每个方案减去参照方案，红 = 变热、蓝 = 变冷，色标对所有 λ 相同，"
                             "差别大颜色深、差别小颜色浅，色标上的数字就是真实的 kW/m²。")
        ref = 0
        if mode == "diff":
            ref = lams.index(st.selectbox("参照 λ", lams, format_func=lambda v: f"λ = {v:g}", key="pareto_ref"))
        st.caption({"shared": "颜色对应真实热流大小，便于看峰值和上限。",
                    "contrast": "同一色标拉到受光区的范围，细小的高低差更清楚；色标数字仍是真实热流。",
                    "diff": "看各 λ 相对参照方案把热流从哪里挪到了哪里；颜色深浅就是变化大小。"}[mode])
    with g:
        _chart(tradeoff_flux_grid(flux, rows, mode=mode, ref=ref), "pareto_flux_grid")
    start = sel if sel in lams else lams[0]
    pick = st.select_slider("查看哪个 λ 的方案", options=lams, value=start, format_func=lambda v: f"λ = {v:g}",
                            key="pareto_pick")
    k = lams.index(pick)
    row = next((r for r in rows if float(r["lambda"]) == pick), {})
    panels = [r for r in res["summary"].get("panels", []) if float(r["lambda"]) == pick]
    a, b = st.columns([1.5, 1])
    with a:
        _chart(tradeoff_flux_map(flux, k, row, mode=mode, ref=ref), "pareto_flux_map")
    with b:
        if panels:
            _chart(panel_flux_bars(panels), "pareto_panel_bars")
    if row:
        tight = max(panels, key=lambda r: r["peak_to_limit"]) if panels else None
        st.caption(f"λ = {pick:g}：吸收功率 {row['power_abs_mw']:.2f} MW，二维 CV {row['cv_2d']:.3f}，"
                   f"细网格复核峰值 {row['peak_flux_kw_m2']:.0f} kW/m²"
                   + (f"（第 {row['hotspot_panel']} 号管屏）" if row.get("hotspot_panel") else "")
                   + (f"；最接近上限的是第 {tight['panel']} 号管屏，评价网格峰值为允许值的 {100 * tight['peak_to_limit']:.0f}%"
                      if tight else "") + "。展开图与管屏柱状图用评价网格，热点位置与峰值以细网格复核为准。")
    _chart(tradeoff_profiles(flux, k), "pareto_profiles")
    if panels:
        with st.expander(f"λ = {pick:g} 各管屏明细"):
            st.dataframe(pd.DataFrame([{
                "管屏": r["panel"], "方位范围 (°)": f"{r['azimuth_from_deg']:.1f} – {r['azimuth_to_deg']:.1f}",
                "峰值 (kW/m²)": round(r["peak_kw_m2"], 0), "允许 (kW/m²)": round(r["limit_kw_m2"], 0),
                "峰值 / 允许": f"{100 * r['peak_to_limit']:.0f}%", "平均吸收热流 (kW/m²)": round(r["mean_absorbed_kw_m2"], 0),
                "吸收功率 (MW)": round(r["absorbed_mw"], 3)} for r in panels]), hide_index=True, width="stretch")

# --------------------------------------------------------------------------- APS solve depth

@st.cache_data(show_spinner=False, max_entries=64)
def _recommendation(case_yaml: str, base_dir: str, task: str, budget_min: float, n_layouts: int) -> dict:
    from cspaps.advisor import recommend

    c = case_from_dict(yaml.safe_load(case_yaml), base_dir=Path(base_dir))
    return recommend(c, task, 60.0 * float(budget_min), n_layouts=n_layouts)


def _depth_label(mode: str) -> str:
    from cspaps.advisor import MODE_ICON, MODE_ZH

    return "当前设置" if mode not in MODE_ZH else f"{MODE_ICON[mode]} {MODE_ZH[mode]}"


def _apply_depth(task: str) -> None:
    """Write the chosen depth's settings into the case (only when the user picks a depth)."""
    from cspaps.advisor import MODES, mode_overrides

    mode = st.session_state.get(f"depth_{task}")
    if mode not in MODES:
        return
    data = st.session_state["case_dict"]
    try:
        c = case_from_dict(copy.deepcopy(data), base_dir=Path(st.session_state["base_dir"]))
    except Exception:  # noqa: BLE001 - the case is invalid: the form shows why
        return
    from cspaps.advisor import _field_size

    try:
        n = _field_size(c, task)
    except Exception:  # noqa: BLE001
        n = None
    for section, values in mode_overrides(c, task, mode, n=n).items():
        data.setdefault(section, {}).update(copy.deepcopy(values))
    st.session_state["ver"] += 1


def _depth_selector(case, task: str, n_layouts: int = 2) -> str:
    """Fast / standard / deep for this task: meaning, time estimate for this field and budget, recommendation."""
    from cspaps.advisor import MODES, fmt_duration

    c1, c2 = st.columns([1, 2.2])
    budget = c1.number_input("这次最多等多久（分钟）", min_value=1, max_value=600, step=5,
                             value=int(st.session_state.get("budget_min", 15)), key=f"budget_{task}",
                             help="软件按镜数和这台计算机的实测速度，估计每一档要算多久，推荐放得下的最深一档。")
    st.session_state["budget_min"] = int(budget)
    try:
        rec = _recommendation(case.to_yaml(), st.session_state["base_dir"], task, float(budget), n_layouts)
    except Exception as exc:  # noqa: BLE001 - a display aid must not block the page
        c2.caption(f"暂时无法估计计算时间：{exc}")
        return "custom"
    opts = {o["mode"]: o for o in rec["options"]}

    def fmt(k):
        if k == "custom":
            return "当前设置（不改动）"
        o = opts[k]
        return f"{o['icon']} {o['label']} · 约 {fmt_duration(o['seconds'])}" + ("（推荐）" if o["recommended"] else "")

    with c2:
        choice = st.radio("计算深度", ["custom", *MODES], format_func=fmt, key=f"depth_{task}", horizontal=True,
                          on_change=_apply_depth, args=(task,),
                          help="快速 = 先看结果；标准 = 日常使用；深度思考 = 定方案前把每一步算细。选中后才会改动设置。")
    shown = rec["recommended"] if choice == "custom" else choice
    o = opts[shown]
    # the overall time estimate shown with the progress bar: only when a depth (not "current settings") is chosen
    st.session_state[f"expected_s_{task}"] = float(o["seconds"]) if choice in MODES else None
    head = ("推荐" if choice == "custom" else "已选") + f" {o['icon']} {o['label']}"
    _callout("info", f"{head} · 预计 {fmt_duration(o['range'][0])} – {fmt_duration(o['range'][1])}"
             + ("（超出校准规模，估计偏粗）" if o.get("extrapolated") else ""), o["text"])
    st.caption(f"{rec['tier']['label']}（{rec['tier']['n_heliostats']:,} 面镜）：{rec['tier']['text']} {rec['reason']}")
    with st.expander("三档分别算什么、改了哪些设置"):
        rows = []
        for m in MODES:
            q = opts[m]
            changed = "；".join(f"{k} = {v}" for sec in q["overrides"].values() for k, v in sec.items())
            rows.append({"档位": f"{q['icon']} {q['label']}", "含义": q["text"],
                         "预计时间": f"{fmt_duration(q['range'][0])} – {fmt_duration(q['range'][1])}",
                         "改动的设置": changed})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(f"时间估计依据：{rec['calibration']}，按 {rec['workers']} 个进程并行。"
                   "在本机运行 `cspaps calibrate 算例.yaml` 可按这台计算机实测校准。" + rec["gpu"])
    return choice


def _receiver_center_inputs(case) -> None:
    data = st.session_state["case_dict"]
    ver = st.session_state["ver"]
    c = list(case.receiver.center)
    cols = st.columns(3)
    new = [cols[i].number_input(lbl, value=float(c[i]), step=1.0, key=f"{ver}:rc.{i}")
           for i, lbl in enumerate(["中心 x (m)", "中心 y (m)", "中心 z (m)"])]
    data.setdefault("receiver", {})["center"] = new


def res_case(res: dict):
    return load_case(Path(res["run_dir"]) / "inputs_case.yaml")


# --------------------------------------------------------------------------- replay

EVENT_ZH = {"cloud_enter": "云进入镜场", "cloud_max": "云影最大", "cloud_leave": "云离开镜场", "dni_drop": "云来 · 日照骤降",
            "dni_rise": "云散 · 日照骤升", "replan": "重新瞄准", "defocus": "散焦指令", "fallback": "引擎回退",
            "over_limit": "超过设备上限", "back_within_limit": "回到上限以内", "margin_used": "用到安全裕度",
            "worst_peak": "本策略最高峰值"}
EVENT_GROUPS = {"云与日照": ("cloud_enter", "cloud_max", "cloud_leave", "dni_drop", "dni_rise"),
                "安全": ("over_limit", "back_within_limit", "margin_used", "worst_peak", "fallback"),
                "镜场指令": ("replan", "defocus")}


def _replay_story(rr, case, run_key: str) -> dict:
    """Scorecard, cloud episodes, events, the clearing moment and the panel timeline of a replay (per run)."""
    from cspaps.replay_story import clearing_spotlight, cloud_episodes, events, panel_timeline, scorecard

    cache = st.session_state.setdefault("_replay_story", {})
    if run_key not in cache:
        cache.clear()
        cache[run_key] = {"score": scorecard(rr, case), "episodes": cloud_episodes(rr.table),
                          "events": events(rr, case), "spot": clearing_spotlight(rr, case),
                          "panels": panel_timeline(rr, case)}
    return cache[run_key]


def _event_text(e) -> str:
    kind, v, det = e["kind"], e["value"], str(e["detail"] or "")
    if kind in ("cloud_enter", "cloud_max"):
        return f"云影下最多 {100 * float(v):.0f}% 的镜子"
    if kind in ("dni_drop", "dni_rise"):
        a, _, b = det.partition("->")
        return f"全场平均 DNI 从晴空的 {100 * float(a):.0f}% 变为 {100 * float(b):.0f}%" if b else ""
    if kind == "replan":
        why = {"dni_changed": "DNI 变化", "dni_missing": "DNI 缺失", "stale_dni": "DNI 过期", "solve_timeout": "求解超时"}
        reasons = "、".join(why.get(r, r) for r in det.split(";") if r)
        return f"{int(v)} 面镜子换瞄准点" + (f"（{reasons}）" if reasons else "")
    if kind == "defocus":
        return f"{int(v)} 面镜子散焦"
    if kind == "fallback":
        return det
    if kind in ("over_limit", "margin_used"):
        return f"最高 {float(v):.2f} × 上限，持续 {float(det or 0):.0f} s"
    if kind == "back_within_limit":
        return f"峰值 {float(v):.2f} × 上限"
    if kind == "worst_peak":
        return f"{float(v):.2f} × 上限（{det} kW/m²）"
    return det


def _replay_verdict(case, rr, story) -> tuple[str, str]:
    """(tone, sentence) answering: what did the clouds do, was every strategy safe, what did it cost."""
    score, eps, spot = story["score"], story["episodes"], story["spot"]
    dur = float(rr.table.drop_duplicates("time")["interval_s"].sum()) / 60.0
    parts = [f"回放 {dur:.0f} 分钟。"]
    if eps:
        def span(e):
            return f"{pd.Timestamp(e['start']):%H:%M:%S}–" + ("回放结束" if e["until_end"] else f"{pd.Timestamp(e['end']):%H:%M:%S}")

        e = max(eps, key=lambda x: x["max_cover"])
        when = (f"云影在 {span(e)} 经过镜场" if len(eps) == 1 else
                f"云影 {len(eps)} 次经过镜场（{'、'.join(span(x) for x in eps[:4])}{' 等' if len(eps) > 4 else ''}）")
        parts.append(f"{when}，最多遮住 {100 * e['max_cover']:.0f}% 的镜子"
                     + (f"，{pd.Timestamp(spot['time']):%H:%M:%S} 突然散开（全场 DNI 从晴空的 {100 * spot['dni_ratio_before']:.0f}% "
                        f"升到 {100 * spot['dni_ratio_at']:.0f}%）" if spot else "") + "。")
    else:
        parts.append("这段时间没有云影经过镜场。")
    tone = "ok"
    for _, r in score.iterrows():
        name = STRAT_ZH.get(r["strategy"], r["strategy"])
        if r["time_over_limit_s"] > 0:
            tone = "bad" if r["strategy"] != "center" else ("warn" if tone == "ok" else tone)
            parts.append(f"{name}超限 {r['time_over_limit_s'] / 60:.1f} 分钟（最高 {r['max_peak_to_limit']:.2f} × 上限）；")
        else:
            parts.append(f"{name}全程在上限内（最高 {r['max_peak_to_limit']:.2f} × 上限）；")
    loss = score["cloud_loss_fraction"].dropna()
    if len(loss):
        parts.append(f"与同一方案在晴空下相比，云使吸热减少约 {100 * float(loss.mean()):.0f}%。")
    safe = score[score["time_over_limit_s"] <= 0].sort_values("feasible_absorbed_mwh", ascending=False)
    if len(safe):
        best = safe.iloc[0]
        parts.append(f"安全且吸热最多的是{STRAT_ZH.get(best['strategy'], best['strategy'])}"
                     f"（{best['feasible_absorbed_mwh']:.3f} MWhₜₕ）")
        if len(safe) > 1 and best["feasible_absorbed_mwh"] > 0:
            second = safe.iloc[1]
            diff = 1 - second["feasible_absorbed_mwh"] / best["feasible_absorbed_mwh"]
            if diff < 0.005:
                parts.append(f"，与{STRAT_ZH.get(second['strategy'], second['strategy'])}只差 {100 * diff:.2f}%")
        parts.append("。")
    else:
        tone = "bad"
        parts.append("没有一种策略全程在上限内。")
    return tone, "".join(parts).replace("；。", "。")


def _replay_scorecard(story) -> None:
    score = story["score"]
    cards = []
    for _, r in score.iterrows():
        over = r["time_over_limit_s"] > 0
        rows = [("超限时长", f"{r['time_over_limit_s'] / 60:.1f} min" if over else "0", "bad" if over else "good"),
                ("最高峰值", f"{r['max_peak_to_limit']:.2f} × 上限", "bad" if r["max_peak_to_limit"] > 1 else ""),
                ("用到安全裕度", f"{r['time_in_margin_s'] / 60:.1f} min", "warn" if r["time_in_margin_s"] > 0 else ""),
                ("吸收热量", f"{r['absorbed_mwh']:.3f} MWhₜₕ", ""),
                ("可行时段的热量", f"{r['feasible_absorbed_mwh']:.3f} MWhₜₕ", ""),
                ("云造成的损失", "—" if r["cloud_loss_fraction"] is None or r["cloud_loss_fraction"] != r["cloud_loss_fraction"]
                 else f"{100 * r['cloud_loss_fraction']:.1f}%", ""),
                ("镜子换瞄准点", f"{int(r['heliostat_moves']):,} 次", ""),
                ("散焦指令", f"{int(r['defocus_commands']):,} 次", "warn" if r["defocus_commands"] else "")]
        body = "".join(f'<div class="r"><span>{escape(k)}</span><b class="{c}">{escape(v)}</b></div>' for k, v, c in rows)
        tone = "bad" if over else "good"
        cards.append(f'<div class="cs-score {tone}"><div class="h">{escape(STRAT_ZH.get(r["strategy"], r["strategy"]))}'
                     f'<span>{"超限" if over else "全程安全"}</span></div>{body}</div>')
    st.markdown(f'<div class="cs-scores">{"".join(cards)}</div>', unsafe_allow_html=True)


def _replay_overview(case, rr, fld, story, run_key: str, labels: list[str], slider_key: str) -> None:
    """The story of the replay, top to bottom: verdict and scorecard, the player, the timeline with its events,
    the moment the clouds clear, the panels over time."""
    from cspaps.gui_plots import panel_strip, replay_player, replay_story_timeline

    times = [f["time"] for f in rr.frames]
    tone, text = _replay_verdict(case, rr, story)
    _section(None, "这次过云发生了什么")
    _callout(tone, "结论", text)
    _replay_scorecard(story)
    sub = rr.extra.get("substep_s") or 0.0
    st.caption(f"每 {case.realtime.step_s:g} s 一个控制时刻（引擎算新方案，下一个控制时刻生效）"
               + (f"；两次控制之间每 {sub:g} s 按真实 DNI 重算热流并在细网格上复核一次" if sub else "")
               + "。“云造成的损失”和虚线的“晴空参考”：同一方案在没有这片云影时的吸收热量（DNI 取算例的站址气象或晴空模型）。")

    cur = labels.index(st.session_state.get(slider_key, labels[0])) if st.session_state.get(slider_key) in labels else 0
    _section(None, "播放：云怎么走，三种策略怎么应对",
             "左边是镜场 DNI 和云影（实线是此刻的云影，箭头是移动方向，虚线是预报时长之后的位置），右边是同一时刻三种策略的吸热器"
             "热流（同一色标）。点“播放”在浏览器里连续播放；标题里 ● 表示控制时刻、新方案生效。")
    _chart(replay_player(case, fld.xyz, rr.frames, rr.table, horizon_s=case.realtime.forecast_horizon_s, start=cur),
           f"rp_player_{run_key}")

    _section(None, "时间轴与事件", "灰色阴影是云影经过镜场的时段，橙色带是安全裕度。点曲线上的一个点或下表中的一个事件，下方“逐时刻细节”就跳到那一刻。")
    ev = _chart(replay_story_timeline(rr.table, story["episodes"], story["events"], case.aps.safety_margin,
                                      selected_time=times[cur]), f"rp_timeline_{run_key}",
                on_select="rerun", selection_mode=("points",))
    try:
        pts = ev["selection"]["points"] if ev else []
    except (KeyError, TypeError):
        pts = []
    if pts and pts[0].get("x") is not None:
        sig = repr((pts[0].get("curve_number"), pts[0].get("point_index")))
        if st.session_state.get(f"_rp_tl_sig_{run_key}") != sig:
            st.session_state[f"_rp_tl_sig_{run_key}"] = sig
            when = pd.Timestamp(pts[0]["x"])
            when = when.tz_localize(times[0].tz) if when.tzinfo is None and times[0].tzinfo is not None else when
            j = int(np.argmin([abs((t - when).total_seconds()) for t in times]))
            st.session_state[slider_key] = labels[j]
            st.rerun()
    evs = story["events"]
    if len(evs):
        groups = st.multiselect("显示的事件", list(EVENT_GROUPS), default=["云与日照", "安全"], key=f"rp_ev_groups_{run_key}")
        kinds = {k for g in groups for k in EVENT_GROUPS[g]}
        shown = evs[evs["kind"].isin(kinds)].reset_index(drop=True)
        view = pd.DataFrame({"时间": [f"{pd.Timestamp(t):%H:%M:%S}" for t in shown["time"]],
                             "对象": [STRAT_ZH.get(s, s) if isinstance(s, str) else "全场" for s in shown["strategy"]],
                             "事件": shown["kind"].map(EVENT_ZH), "说明": [_event_text(e) for _, e in shown.iterrows()]})
        sel = st.dataframe(view, hide_index=True, height=min(38 + 35 * len(view), 320), on_select="rerun",
                           selection_mode="single-row", key=f"rp_events_{run_key}_{'-'.join(sorted(groups))}")
        rows = getattr(getattr(sel, "selection", None), "rows", None) or []
        if rows:
            sig = f"{groups}:{rows[0]}"
            if st.session_state.get(f"_rp_ev_sig_{run_key}") != sig:
                st.session_state[f"_rp_ev_sig_{run_key}"] = sig
                t = f"{pd.Timestamp(shown['time'].iloc[rows[0]]):%H:%M:%S}"
                if t in labels:
                    st.session_state[slider_key] = t
                    st.rerun()

    spot = story["spot"]
    if spot:
        _replay_spotlight(case, rr, fld, spot, labels, slider_key)
    _section(None, "各管屏随时间", "每块管屏的最高热流与允许热流之比（评价网格），青色线圈出达到上限的时段；整台吸热器的复核峰值见时间轴。")
    _chart(panel_strip(times, story["panels"]), f"rp_panels_{run_key}")


def _replay_spotlight(case, rr, fld, spot, labels, slider_key) -> None:
    """The moment the clouds clear: the plan made under the shadow meets the full DNI."""
    grid = build_grid(case.receiver)
    t_at = pd.Timestamp(spot["time"])
    t_end = pd.Timestamp(spot["window_end"])
    over = [STRAT_ZH.get(s, s) for s, v in spot["strategies"].items() if v["over_limit"]]
    _section(None, f"云散瞬间 · {t_at:%H:%M:%S}",
             f"全场 DNI 在一个采样间隔内从晴空的 {100 * spot['dni_ratio_before']:.0f}% 升到 {100 * spot['dni_ratio_at']:.0f}%。"
             f"到 {t_end:%H:%M:%S} 为止，镜子执行的还是云散之前定下的方案（新方案要到下一个控制时刻才生效），云散时的风险就在这段时间里。"
             + (f"这一次 {'、'.join(over)} 在这段时间里超过了设备上限。" if over else "这一次各策略在这段时间里都在上限以内。")
             + "每种策略左图是云散前一刻，右图是这段时间里峰值最高的一刻（同一色标）。")
    strats = list(spot["strategies"])
    zmax = max(float(np.max(rr.frames[x]["plans"][s]["flux"])) for s in strats
               for x in (spot["before"], spot["strategies"][s]["worst"])) / 1e3
    cols = st.columns(len(strats))
    for col, s in zip(cols, strats):
        info = spot["strategies"][s]
        with col:
            verdict = ("超限" if info["over_limit"] else "在上限内")
            st.markdown(f"**{STRAT_ZH.get(s, s)}** · {verdict}")
            st.caption(f"峰值 {info['before_peak_to_limit']:.2f} → {info['peak_to_limit']:.2f} × 上限"
                       f"（{pd.Timestamp(info['time']):%H:%M:%S}，{info['peak_flux_kw_m2']:.0f} kW/m²）")
            for idx, name in ((spot["before"], "云散前"), (info["worst"], "云散后、新方案生效前的最高峰值")):
                plan = rr.frames[idx]["plans"][s]
                _chart(receiver_map(case, grid, plan["flux"], f"{name} · {pd.Timestamp(rr.frames[idx]['time']):%H:%M:%S}",
                                    zmax=zmax, hotspot=plan.get("check"), height=230), f"rp_spot_{s}_{idx}_{name}")
            top = info.get("top_contributors") or []
            if top:
                ids = np.asarray(fld.ids)
                names = [str(int(ids[c["heliostat"]])) if c["heliostat"] < len(ids) else str(c["heliostat"]) for c in top]
                st.caption("热点的主要贡献镜：" + "、".join(f"{n}（{c['flux_kw_m2']:.0f} kW/m²）" for n, c in zip(names, top)))
    pred = spot["strategies"].get("aps_predictive")
    react = spot["strategies"].get("aps_reactive")
    jump = lambda v: v["peak_to_limit"] - v["before_peak_to_limit"]  # noqa: E731
    if pred and react and ((react["over_limit"] and not pred["over_limit"]) or jump(react) > jump(pred) + 0.05):
        _callout("info", "为什么含预测的策略更稳",
                 "“APS · 当前 DNI”只按此刻测到的 DNI 校核热流：云下 DNI 低，它会把更多镜子集中到吸热器上，云一散，这些光斑同时变亮。"
                 "“APS · 含 DNI 预测”按方案生效时段内预报的最高 DNI 校核（云会移开的地方按晴空算），所以云散时峰值只从 "
                 f"{pred['before_peak_to_limit']:.2f} 变到 {pred['peak_to_limit']:.2f} × 上限，而前者从 "
                 f"{react['before_peak_to_limit']:.2f} 变到 {react['peak_to_limit']:.2f}。")
    if st.button("在下方“逐时刻细节”里看这一刻", key=f"rp_spot_jump_{t_at:%H%M%S}"):
        st.session_state[slider_key] = labels[spot["at"]] if spot["at"] < len(labels) else labels[-1]
        st.rerun()


def _ops_replay(case, historical: dict | None = None) -> None:
    if case is None:
        st.warning("请先在「全部参数」中修正当前算例。")
        return
    if historical is not None:
        res = historical
        last_case = load_case(Path(res["run_dir"]) / "inputs_case.yaml")
    else:
        if "res_rt" not in st.session_state:
            _section(None, "场地预览", "当前镜场、塔位与塔周禁排区。")
            try:
                field = build_field(case)
                _chart(field_map(case, field.xyz, field.ids, title=f"当前镜场 · {field.n:,} 面定日镜",
                                 preview=True), "replay_site_preview")
            except (OSError, ValueError) as exc:
                st.error(f"镜场坐标无法读取。{exc}")
        else:
            st.markdown("**回放工况**")
            last_case = load_case(Path(st.session_state["res_rt"]["run_dir"]) / "inputs_case.yaml")
            st.write(f"{last_case.realtime.start} · {last_case.site.timezone}")
        with _card("replay_settings"):
            _section(None, "回放设置")
            _section_form("realtime", expanded=True, fields=["scenario", "start", "duration_min", "step_s", "substep_s"],
                          title="云影与时间")
            _weather_window(case, case.realtime.start)
            _job_button("rt", "运行回放", wf.task_realtime, progress=True)
            st.caption("使用当前算例即可运行，结果可按时刻查看。")
        case, _ = _case()
        _job_error("rt")
        advanced = [f.name for f in dataclasses.fields(_SECTIONS["realtime"])
                    if f.name not in ("scenario", "start", "duration_min", "step_s", "substep_s")]
        _section_form("realtime", fields=advanced, title="回放时间、预测与云层参数")
        _section_form("engine", title="控制周期与回退策略")
        res = st.session_state.get("res_rt")
        if res is None:
            return
    case = last_case
    _capture_chart_run(res)
    rr, fld = res["result"], res["field"]
    times = [f["time"] for f in rr.frames]
    strategies = list(rr.frames[0]["plans"]) if rr.frames else []
    run_key = hashlib.sha1(str(res["run_dir"]).encode()).hexdigest()[:10]
    labels = [f"{t:%H:%M:%S}" for t in times]
    slider_key = f"ops_t_{run_key}"
    if st.session_state.get(slider_key) not in labels:
        st.session_state[slider_key] = labels[0]
    if rr.frames and "cloud_cover" in rr.table:
        _replay_overview(case, rr, fld, _replay_story(rr, case, run_key), run_key, labels, slider_key)
    else:
        st.info("这是旧版回放记录，没有云影统计。重新运行一次回放，就能看到结论、播放、事件和云散瞬间。")
    _section(None, "逐时刻细节", "选一个时刻和一个策略，看镜场 DNI、吸热器热流、各项指标；点镜子或吸热器上的点看明细。")
    c1, c2 = st.columns([2, 3])
    strat = c1.radio("显示策略", strategies, format_func=lambda s: STRAT_ZH.get(s, s), horizontal=True,
                     key=f"ops_strat_{run_key}")
    k = labels.index(c2.select_slider("回放时间", options=labels, key=slider_key))
    frame, row = rr.frames[k], rr.table[(rr.table["time"] == times[k]) & (rr.table["strategy"] == strat)].iloc[0]
    plan = frame["plans"][strat]
    chk = plan["check"] or {}
    limit_kw = (row["peak_flux_kw_m2"] / row["peak_to_limit"]) if row["peak_to_limit"] > 0 else float("nan")
    _status_header([
        ("时间", f"{times[k]:%Y-%m-%d %H:%M:%S}"),
        ("数据来源", CHOICE_LABELS["realtime.scenario"].get(case.realtime.scenario, case.realtime.scenario)),
        ("数据新鲜度", "延迟 %.0f s" % case.realtime.dni_delay_s if case.realtime.dni_delay_s else "实时"),
        ("当前策略", STRAT_ZH.get(strat, strat)),
        ("指令状态", STATE_ZH.get(row["plan_state"], row["plan_state"])),
        ("截获功率", f"{row['p_intercepted_mw']:.3f} MW"),
        ("吸收功率", f"{row['p_absorbed_mw']:.3f} MW"),
        ("最高通量（复核）", f"{row['peak_flux_kw_m2']:.1f} kW/m²，{int(row['hotspot_panel'])} 号管屏"),
        ("距上限余量", f"{(limit_kw - row['peak_flux_kw_m2']):.1f} kW/m²"),
        ("散焦镜数", f"{int(row['n_defocused'])} 面"),
        ("新增散焦指令", f"{int(row.get('n_defocus_commands', 0))} 面"),
        ("全塔影且保持瞄准", f"{int(row.get('n_tracking_in_tower_shadow', 0))} 面"),
        ("二维 / 周向 / 高度 CV", " / ".join(
            f"{row[k]:.3f}" if np.isfinite(row[k]) else "—"
            for k in ("uniformity_cv_2d", "uniformity_cv_circ", "uniformity_cv_height"))),
        ("均匀度状态", UNIFORMITY_ZH.get(row["uniformity_status"], row["uniformity_status"])),
        ("该时段可行", "是" if row["operational_feasible"] else "否"),
    ])
    grid = build_grid(case.receiver)
    left, right = st.columns([1, 1])
    with left:
        sel_id = st.session_state.get("ops_sel_id")
        fig = field_map(case, fld.xyz, fld.ids, values=frame["dni"], label="DNI (W/m²)", colorscale="Blues",
                        cmin=0, title="镜场 DNI（图层：模拟）", selected=sel_id,
                        hover=[f"ID {i}<br>DNI {d:.0f} W/m²" for i, d in zip(fld.ids, frame["dni"])],
                        inactive=~plan["active"], sun_angles=frame.get("sun_angles"),
                        shadow_fraction=plan["tower_fraction"])
        ev = _chart(fig, f"ops_field_{k}_{strat}", on_select="rerun", selection_mode=("points",))
        pts = getattr(getattr(ev, "selection", None), "points", None) or []
        if pts and pts[0].get("customdata") is not None:
            st.session_state["ops_sel_id"] = int(np.atleast_1d(pts[0]["customdata"])[0])
    with right:
        sel_cell = st.session_state.get("ops_sel_cell")
        fig = receiver_map(case, grid, plan["flux"], title="接收器展开通量（粗网格；× = 细网格复核热点）",
                           hotspot=chk if chk else None, aims=(plan["aim_azimuth"], plan["aim_z"]), selected_cell=sel_cell)
        ev = _chart(fig, f"ops_rec_{k}_{strat}", on_select="rerun", selection_mode=("points",))
        pts = getattr(getattr(ev, "selection", None), "points", None) or []
        if pts:
            st.session_state["ops_sel_cell"] = (float(pts[0]["x"]), float(pts[0]["y"]))
    _chart(replay_timeline(rr.table, "peak_to_limit", "峰值 / 设备限值", times[k], 1.0), f"tl_{k}")
    d1, d2 = st.columns(2)
    with d1:
        sid = st.session_state.get("ops_sel_id")
        if sid is not None and np.any(fld.ids == sid):
            i = int(np.flatnonzero(fld.ids == sid)[0])
            prev = rr.frames[k - 1]["plans"][strat] if k > 0 else plan
            st.subheader(f"镜子 {sid}")
            st.table(pd.DataFrame({
                "项目": ["DNI (W/m²)", "原瞄准点 (方位°, 高度 m)", "计划瞄准点 (方位°, 高度 m)", "状态"],
                "值": [f"{frame['dni'][i]:.1f}", f"{prev['aim_azimuth'][i]:.2f}, {prev['aim_z'][i]:.2f}",
                      f"{plan['aim_azimuth'][i]:.2f}, {plan['aim_z'][i]:.2f}",
                      "工作" if plan["active"][i] else ("散焦：回退策略" if row["plan_state"] == "fallback" else "散焦：通量限值")],
            }))
        else:
            st.caption("点击镜场图中的镜子查看明细")
    with d2:
        cell = st.session_state.get("ops_sel_cell")
        if cell is not None:
            az, z = cell
            lim = float(incident_limit_w_m2(case.receiver, az, z)) / 1e3
            df, total = _contributors(case, fld, times[k], frame["dni"], (plan["aim_azimuth"], plan["aim_z"]),
                                      plan["active"], az, z)
            st.subheader(f"选中位置 · 方位 {az:.1f}°，高度 {z:.2f} m")
            st.write(f"{int(panel_of(case.receiver, az)) + 1} 号管屏；入射通量 {total:.1f} kW/m²，限值 {lim:.0f} kW/m²")
            st.dataframe(df, hide_index=True)
        else:
            st.caption("点击接收器图查看该点的限值和主要贡献镜")
    st.subheader("策略对比")
    summ = rr.summary()
    comp = pd.DataFrame({STRAT_ZH.get(s, s): {
        "截获热量 (MWhₜₕ)": v["energy_mwh"], "原始吸收热量 (MWhₜₕ)": v["absorbed_energy_mwh"],
        "可行吸收热量 (MWhₜₕ)": v["feasible_absorbed_energy_mwh"],
        "最高复核通量 (kW/m²)": v["max_peak_flux_kw_m2"],
        "均匀度不合格 (min)": round(v["hours_uniformity_failed"] * 60, 2),
        "超限时长 (min)": v["time_over_limit_min"], "平均调整镜数": v["mean_heliostats_moved"],
        "引擎延迟 P50 (s)": v.get("engine_latency_p50_s", "—"), "引擎延迟 P95 (s)": v.get("engine_latency_p95_s", "—"),
        "回退 / 不可执行次数": str({STATE_ZH.get(a, a): b for a, b in v.get("plan_states", {}).items()})}
        for s, v in summ.items()}).astype(str)
    st.dataframe(comp)
    st.caption("每个采样点代表到下一点之间的时段。可行吸收热量只累计通过通量、均匀度和最低负荷检查的时段。")
    with st.expander("下载与全部图表"):
        _show_files(res, images=[])


# --------------------------------------------------------------------------- theory

def page_theory(case) -> None:
    _hero("方法与理论", "瞄准策略与约束", "了解单镜光学响应、允许能流密度（AFD）与整场复核。")
    t1, t2, t4 = st.tabs(["光学模型", "APS 瞄准优化", "适用范围"])
    with t1:
        _section(None, "单镜功率链")
        st.latex(r"P_i = \mathrm{DNI}_i\,A\;\eta_{\cos}\;\rho\,c\;\eta_{shd}\;\eta_{blk}\;\eta_{att}\;\eta_{int}")
        st.markdown("- 余弦：镜面法向为太阳方向与镜→瞄准点方向的角平分线；\n"
                    "- 阴影与遮挡：镜面采样点光线与邻镜矩形、塔身求交；\n"
                    "- 大气衰减：Vittitoe–Biggs 或 Beer–Lambert；\n"
                    "- 光斑：HFLCAL 圆高斯，$\\sigma = D\\sqrt{\\sigma_{sun}^2+(2\\sigma_{slope})^2+(2\\sigma_{track})^2+\\sigma_{spec}^2+\\sigma_{ast}^2}$，"
                    "投影到圆柱面并乘入射余弦；截断效率用一维 Gauss–Legendre 积分，与网格无关。")
        st.latex(r"Q_j=\sum_{i,k} D_i\,K_{ikj}\,x_{ik},\qquad q_j=\alpha_j Q_j,\qquad P_{abs}=\sum_j A_j q_j")
        st.markdown("$K_{ikj}$ 为镜 $i$ 瞄准候选点 $k$ 时在吸热器网格 $j$ 上的单位 DNI 热流响应，$x_{ik}\\in\\{0,1\\}$ 为瞄准选择。")
    with t2:
        _section(None, "问题表述")
        st.markdown("给定镜场、吸热器几何与 DNI 分布 $D_i$，逐格检查允许能流密度 AFD。若厂家给出吸收口径，先换算为等效入射限值。")
        st.latex(r"\bar q_H=\frac{1}{A_H}\sum_{j\in H}A_jq_j,\qquad \sigma_H=\sqrt{\frac{1}{A_H}\sum_{j\in H}A_j(q_j-\bar q_H)^2},"
                 r"\qquad \mathrm{CV}_{2D}=\sigma_H/\bar q_H")
        st.latex(r"\textbf{加权模式：}\quad \max_{x}\; P_{abs}(x)-\lambda\,A_H\,\sigma_H(x)"
                 r"\quad \text{s.t.}\;\; \sum_k x_{ik}\le 1,\;\; Q_j(x)\le(1-m)\,\mathrm{AFD}_j")
        st.latex(r"\textbf{上限模式：}\quad \max_{x}\; P_{abs}(x)\quad \text{s.t.}\;\; \mathrm{CV}_{2D}\le\varepsilon,\;"
                 r"P_H\ge P_{min},\; Q_j\le(1-m)\mathrm{AFD}_j")
        st.markdown("超参数 $\\lambda$ 控制均匀性的重要性：$A_H\\sigma_H=\\mathrm{CV}_{2D}\\,P_H$，"
                    "所以目标等价于 $P_{abs}-\\lambda\\,\\mathrm{CV}_{2D}\\,P_H$；考核区为整个吸热器时即 $P(1-\\lambda\\,\\mathrm{CV})$。")
        _section(None, "最优解存在吗？")
        st.write("离散瞄准点构成有限集合。找到满足通量、均匀度及最低负荷的方案，就能确认最优解存在。"
                 "穷举或能量上界可证明不可行，其余情况保留为可行性待定。")
        _section(None, "联合姿态与最优性")
        st.write("不同镜面姿态会改变相邻镜子的受光。固定响应模型用于生成方案，最终使用联合姿态重算功率、通量与目标。"
                 "小规模问题枚举全部组合，大规模问题采用局部搜索，并用无遮挡的逐镜功率上界量化差距。")
        _section(None, "求解流程")
        st.markdown("1. 光斑尺寸优先的贪心构造（满足通量约束）→ 坐标下降；\n"
                    "2. 均匀度：增量更新 $\\sum q, \\sum q^2$ 的坐标搜索（加权模式）或对 $\\mu$ 二分（上限模式）；\n"
                    "3. 对偶上界，同时得到松弛解；\n"
                    "4. 松弛引导取整（确定性 + 随机取整）→ 通量修复 → 局部搜索，保留更优方案；\n"
                    "5. 自适应细网格、完整光斑复核，超限热点加入约束重解；\n"
                    "6. 小规模问题可用 SCIP 求混合整数二阶锥规划的精确最优作为基准。")
    with t4:
        st.markdown("- 证书是针对**模型**的：候选瞄准点集合、求解网格与复核热点、代表工况采样。加密候选点和工况后，结论随之收敛。\n"
                    "- HFLCAL 把光斑视为圆高斯，大入射角下偏保守约 1%；可用内置 MCRT 或导出 SolTrace 对标校验。\n"
                    "- 未建模吸热器内部传热；温度约束由逐管屏通量上限、高度分布系数和偏差系数代替。\n"
                    "- 演示算例的气象为阿克塞地区 NASA POWER 2024 年逐时 DNI，镜场与吸热器尺寸为模拟设计输入，"
                    "客户提供真实数据后直接替换即可。")


# --------------------------------------------------------------------------- single-instant cloud comparison

CLOUD_SHORT = {"clear": "① 云前 · 方案 A", "cloud_keep": "③ 云来 · 沿用 A", "cloud_aps": "④ 云来 · 重新 APS",
               "clear_keep": "⑤ 云散 · 仍用 C", "cloud_safe": "④′ 云来 · 防云散 APS", "clear_safe": "⑤′ 云散 · 用 S"}


def _state_numbers(s: dict, ref: dict | None = None) -> None:
    def delta(key, digits=2, unit=""):
        if ref is None:
            return ""
        d = s[key] - ref[key]
        return f"较云前 {d:+.{digits}f}{unit}"

    tone = "good" if s["flux_status"] == "ok" else ("warn" if s["flux_status"] == "margin_reduced" else "bad")
    _kpis([
        ("吸收热功率 P", f"{s['p_abs_mw']:.3f}", "MW", delta("p_abs_mw", 3, " MW")),
        ("不均匀量 U = A_H·σ_H", f"{s['u_mw']:.3f}", "MW", f"二维 CV {_format_number(s['cv_2d'], 3)} · 周向 {_format_number(s['cv_circ'], 3)}"),
        ("目标 J = P − λU", f"{s['objective_mw']:.3f}", "MW", delta("objective_mw", 3, " MW")),
        ("峰值热流（细网格复核）", f"{s['peak_flux_kw_m2']:.0f}", "kW/m²", f"占设备上限 {100 * s['peak_to_limit']:.0f}%", tone),
        ("工作 / 散焦镜", f"{s['n_active']} / {s['n_defocused']}", "面", f"相对方案 A 改变瞄准 {s['n_changed_vs_a']} 面"),
    ])


def _cloud_compare_inputs(case) -> None:
    with _card("cloud_inputs"):
        _section(1, "设定时刻与随机云", "云影冻结在所选时刻：先求晴空下的瞄准方案 A，再让云落到镜场上，对比“沿用 A”与“重新 APS”。")
        default_time = _default_time(case)
        c1, c2, c3, c4 = st.columns(4)
        date = c1.date_input("日期", value=default_time.date(), key=f"cc_date:{case.name}")
        tm = c2.time_input("当地时间", value=default_time.time(), key=f"cc_time:{case.name}", step=300)
        _weather_window(case, f"{date} {tm}")
        n_cl = c3.number_input("云的数量", 1, 8, 2, key="cc_n")
        seed = c4.number_input("随机种子（换一组云）", 0, 9999, 3, key="cc_seed")
        c1, c2, c3 = st.columns(3)
        rad = c1.slider("云影半径范围 (m)", 20, 400, (60, 140), 10, key="cc_rad")
        tau = c2.slider("云影透过率范围", 0.0, 1.0, (0.10, 0.35), 0.05, key="cc_tau",
                        help="云影中心处 DNI 保留的比例，0 = 完全遮挡。")
        u = case.uniformity
        lam0 = float(u.weight) if (u.enabled and u.mode == "weighted") else 0.0
        lam = c3.slider("瞄准均匀度权重 λ", 0.0, 2.0, lam0, 0.05, key="cc_lam",
                        help="问题一的目标 P − λ·A_H·σ_H；λ = 0 只追求吸收功率。")
        _job_button("cloud", "▶  计算 云前 / 云来 / 重新 APS 对比", wf.task_cloud_compare, f"{date} {tm}",
                    n_clouds=int(n_cl), radius_m=tuple(float(v) for v in rad), transmittance=tuple(float(v) for v in tau),
                    seed=int(seed), lam_aps=float(lam), progress=True)
        _job_error("cloud")


def _cloud_results(res: dict) -> None:
    _capture_chart_run(res)
    st_ = {s["key"]: s for s in res["states"]}
    for k, s in st_.items():
        s["short"] = CLOUD_SHORT[k]
    case, fld, grid = res["case"], res["field"], res["grid"]
    summ = res["summary"]
    a, b, c, d = st_["clear"], st_["cloud_keep"], st_["cloud_aps"], st_["clear_keep"]
    safe, safe_clear = st_["cloud_safe"], st_["clear_safe"]
    lam = summ["lambda_aps"]
    cmin, cmax = 0.0, float(np.max(a["dni"])) * 1.02
    zmax = max(float(np.max(s["flux"])) for s in res["states"]) / 1e3

    def sp(state):  # spot size of every mirror for this state's aims (same sun for all states)
        return _spots(case, fld.xyz, state["aim_azimuth"], state["aim_z"], summ["sun_elevation_deg"],
                      summ["sun_azimuth_deg"])

    _section(None, "云影对比结果",
             f"{summ['time'][:16].replace('T', ' ')} · 太阳高度角 {summ['sun_elevation_deg']:.1f}° · 晴空 DNI {summ['dni_clear_w_m2']:.0f} W/m² · "
             f"λ = {lam:g} · {summ['n_heliostats']} 面定日镜")
    _kpis([
        ("① 云前吸收功率", f"{a['p_abs_mw']:.2f}", "MW", f"二维 CV {_format_number(a['cv_2d'], 3)}"),
        ("③ 云来 · 不改策略", f"{b['p_abs_mw']:.2f}", "MW",
         f"{100 * (b['p_abs_mw'] / max(a['p_abs_mw'], 1e-9) - 1):+.1f}% · CV {_format_number(b['cv_2d'], 3)}", "warn"),
        ("④ 云来 · 重新 APS", f"{c['p_abs_mw']:.2f}", "MW",
         f"目标 J {c['objective_mw'] - b['objective_mw']:+.3f} MW · CV {_format_number(c['cv_2d'], 3)}", "good"),
        ("被云遮挡", f"{summ['shaded_heliostats']}", "面", f"平均透过率 {100 * summ['mean_transmittance']:.0f}%", "navy"),
        ("⑤ 云突然散去 · 仍用 C", f"{d['peak_flux_kw_m2']:.0f}", "kW/m²", f"占上限 {100 * d['peak_to_limit']:.0f}%",
         "bad" if d["peak_to_limit"] > 1 else ("warn" if d["peak_to_limit"] > 0.95 else "good")),
    ])
    gain = c["objective_mw"] - b["objective_mw"]
    _callout("info", "怎么读这组结果",
             f"云遮住 {summ['shaded_heliostats']} 面镜后，沿用晴空方案的吸收功率降到 {b['p_abs_mw']:.2f} MW，受热也变得不均匀"
             f"（CV {_format_number(a['cv_2d'], 3)} → {_format_number(b['cv_2d'], 3)}）。按云下 DNI 重新求解后，目标 J 提高 {gain:.3f} MW，"
             f"CV 回到 {_format_number(c['cv_2d'], 3)}。如果云在执行方案 C 时突然散去，峰值为设备上限的 {100 * d['peak_to_limit']:.0f}%；"
             f"按晴空 DNI 校核通量的方案 S 在云散后峰值为上限的 {100 * safe_clear['peak_to_limit']:.0f}%。")
    from cspaps.gui_plots import cloud_story_strip

    _section(None, "一图看懂：云来 → 怎么应对 → 云散",
             "同一色标下的吸热器热流。从左到右：云来之前的方案 A；云来了还沿用 A；按云下 DNI 重新 APS 得到方案 C；云突然散去而"
             "仍在执行 C（最危险）；防云散的方案 S 在云下和云散后。红框 = 超过设备上限。")
    order = ["clear", "cloud_keep", "cloud_aps", "clear_keep", "cloud_safe", "clear_safe"]
    _chart(cloud_story_strip(case, grid, [st_[k] for k in order if k in st_], zmax), "cc_story")
    tabs = st.tabs(["① 云来之前", "② 云来了 · DNI 变化", "③ 不改变策略", "④ 重新 APS", "⑤ 云散风险与防云散方案", "全部数值与下载"])
    with tabs[0]:
        _state_numbers(a)
        l, r = st.columns([1, 1.25])
        with l:
            _chart(field_dni_map(case, fld.xyz, fld.ids, a["dni"], sun_angles=(summ["sun_elevation_deg"], summ["sun_azimuth_deg"]),
                                 shadow_fraction=a["tower_fraction"], title="镜场 DNI（晴空，全场均匀）", cmin=cmin,
                                 cmax=cmax, height=430), "cc_dni_a")
        with r:
            _chart(receiver_aims_map(case, grid, a["flux"], a["aim_azimuth"], a["aim_z"], a["active"], fld.ids, a["dni"],
                                     title="吸热器展开 · 热流与每面镜中心的瞄准点（点色 = 该镜 DNI）", zmax=zmax, cmin=cmin, cmax=cmax, height=430, spots=sp(a)),
                   "cc_rec_a")
        l, r = st.columns(2)
        with l:
            _chart(aim_scene_3d(case, fld.xyz, a["dni"], a["aim_azimuth"], a["aim_z"], a["active"],
                                sun_angles=(summ["sun_elevation_deg"], summ["sun_azimuth_deg"]), beam_power=a["mirror_power_kw"],
                                shadow_fraction=a["tower_fraction"],
                                title="三维示意：镜面中心 → 瞄准点（抽样光束）", cmin=cmin, cmax=cmax), "cc_3d_a")
        with r:
            _chart(receiver_aims_3d(case, grid, a["flux"], fld.xyz, a["aim_azimuth"], a["aim_z"], a["active"], a["dni"],
                                    fld.ids, beam_power=a["mirror_power_kw"],
                                    title="吸热器近景：热流与送达镜子的瞄准点", zmax=zmax), "cc_r3d_a")
    with tabs[1]:
        tau = res["transmittance"]
        _kpis([("塔影下的镜子", f"{a['n_tracking_in_tower_shadow']} 面保持瞄准", "全塔影", "不发散焦指令"),
               ("平均 DNI（云前 → 云来）", f"{np.mean(a['dni']):.0f} → {np.mean(b['dni']):.0f}", "W/m²"),
               ("最低 DNI", f"{np.min(b['dni']):.0f}", "W/m²", "云影中心"),
               ("被遮挡（透过率 < 95%）", f"{summ['shaded_heliostats']}", "面", f"占 {100 * summ['shaded_heliostats'] / fld.n:.0f}%"),
               ("云影", f"{len(res['clouds'])}", "块", " · ".join(f"r {cl.radius:.0f} m, τ {cl.transmittance:.2f}"
                                                                  for cl in res["clouds"][:3]))])
        l, r = st.columns(2)
        with l:
            _chart(field_dni_map(case, fld.xyz, fld.ids, a["dni"], sun_angles=(summ["sun_elevation_deg"], summ["sun_azimuth_deg"]),
                                 shadow_fraction=a["tower_fraction"], title="云来之前", cmin=cmin, cmax=cmax, height=430),
                   "cc_dni_a2")
        with r:
            _chart(field_dni_map(case, fld.xyz, fld.ids, b["dni"], sun_angles=(summ["sun_elevation_deg"], summ["sun_azimuth_deg"]),
                                 shadow_fraction=b["tower_fraction"], clouds=res["clouds"], title="云来之后（紫色为塔影，虚线为云影边界）",
                                 cmin=cmin, cmax=cmax, height=430), "cc_dni_b")
        st.caption(f"透过率分布：最小 {tau.min():.2f}，中位 {np.median(tau):.2f}；云影边缘按平滑过渡建模。")
    with tabs[2]:
        _state_numbers(b, a)
        l, r = st.columns([1.25, 1])
        with l:
            _chart(receiver_aims_map(case, grid, b["flux"], b["aim_azimuth"], b["aim_z"], b["active"], fld.ids, b["dni"],
                                     title="沿用方案 A：瞄准点不变（点色 = 云下 DNI）", zmax=zmax, cmin=cmin, cmax=cmax, height=420, spots=sp(b)), "cc_rec_b")
        with r:
            _chart(flux_diff_map(case, grid, a["flux"], b["flux"], "热流变化（云来 · 沿用 A − 云前）"), "cc_diff_ab")
        st.caption("被遮挡镜子的光斑变暗，原本相互补齐的热流出现缺口：总吸热减少，受热不均匀度上升。")
    with tabs[3]:
        _state_numbers(c, a)
        l, r = st.columns([1.25, 1])
        with l:
            _chart(receiver_aims_map(case, grid, c["flux"], c["aim_azimuth"], c["aim_z"], c["active"], fld.ids, c["dni"],
                                     prev=(a["aim_azimuth"], a["aim_z"], a["active"]),
                                     title="重新 APS：新瞄准点（白线 = 从方案 A 的移动）", zmax=zmax, cmin=cmin, cmax=cmax, height=420, spots=sp(c)), "cc_rec_c")
        with r:
            _chart(flux_diff_map(case, grid, b["flux"], c["flux"], "热流变化（重新 APS − 沿用 A）"), "cc_diff_bc")
        l, r = st.columns(2)
        with l:
            _chart(aim_scene_3d(case, fld.xyz, c["dni"], c["aim_azimuth"], c["aim_z"], c["active"],
                                sun_angles=(summ["sun_elevation_deg"], summ["sun_azimuth_deg"]), beam_power=c["mirror_power_kw"],
                                shadow_fraction=c["tower_fraction"],
                                title="三维示意：云下的新方案", cmin=cmin, cmax=cmax), "cc_3d_c")
        with r:
            _chart(receiver_aims_3d(case, grid, c["flux"], fld.xyz, c["aim_azimuth"], c["aim_z"], c["active"], c["dni"],
                                    fld.ids, beam_power=c["mirror_power_kw"], title="吸热器近景：送达镜子的瞄准点", zmax=zmax), "cc_r3d_c")
        st.caption(f"{c['n_changed_vs_a']} 面镜子改变了瞄准点，平均移动 {c['mean_aim_shift_m']:.2f} m（吸热器表面）。"
                   "方案 A 也参与了重新求解的比较，所以重新 APS 的目标值不会低于沿用 A。")
    with tabs[4]:
        l, r = st.columns(2)
        with l:
            st.markdown("**云突然散去，仍执行方案 C**")
            _state_numbers(d, a)
            _chart(receiver_aims_map(case, grid, d["flux"], d["aim_azimuth"], d["aim_z"], d["active"], fld.ids, d["dni"],
                                     title="晴空 DNI 下执行云下方案 C", zmax=zmax, cmin=cmin, cmax=cmax, height=380, hotspot=d["hotspot"], spots=sp(d)), "cc_rec_d")
        with r:
            st.markdown("**防云散方案 S：通量按晴空 DNI 校核，目标按云下 DNI**")
            _state_numbers(safe_clear, a)
            _chart(receiver_aims_map(case, grid, safe_clear["flux"], safe_clear["aim_azimuth"], safe_clear["aim_z"],
                                     safe_clear["active"], fld.ids, safe_clear["dni"], title="云散后执行方案 S",
                                     zmax=zmax, cmin=cmin, cmax=cmax, height=380, hotspot=safe_clear["hotspot"], spots=sp(safe_clear)), "cc_rec_s")
        st.caption(f"云下方案 S 的吸收功率 {safe['p_abs_mw']:.3f} MW（方案 C {c['p_abs_mw']:.3f} MW）：为云突然散去预留的代价。"
                   "在线引擎的“含 DNI 预测”策略按同样的原则约束通量。")
    with tabs[5]:
        states = res["states"]
        _chart(state_bars(states), "cc_bars")
        tbl = pd.DataFrame([{
            "状态": s["short"], "平均 DNI (W/m²)": round(float(np.mean(s["dni"])), 1), "吸收功率 P (MW)": round(s["p_abs_mw"], 4),
            "截获功率 (MW)": round(s["p_int_mw"], 4), "U = A_H·σ_H (MW)": round(s["u_mw"], 4), "J = P − λU (MW)": round(s["objective_mw"], 4),
            "二维 CV": _format_number(s["cv_2d"], 4), "周向 CV": _format_number(s["cv_circ"], 4),
            "峰值 (kW/m²)": round(s["peak_flux_kw_m2"], 1), "占上限": f"{100 * s['peak_to_limit']:.1f}%",
            "复核": STATE_ZH.get(s["flux_status"], s["flux_status"]) if s["flux_status"] != "over_limit" else "超限",
            "工作镜": s["n_active"], "散焦镜": s["n_defocused"], "相对 A 改变": s["n_changed_vs_a"]} for s in states])
        st.dataframe(tbl, hide_index=True)
        _show_files(res, images=[])


def _cloud_compare(case) -> None:
    if case is None:
        st.warning("请先在「参数设置」中修正当前算例。")
        return
    _cloud_compare_inputs(case)
    res = st.session_state.get("res_cloud")
    if res is not None:
        _cloud_results(res)


def page_replay(case) -> None:
    _hero("运行仿真", "云影与在线 APS",
          "单时刻对比：云来之前的镜场 DNI、各定日镜中心对应的瞄准点和吸热器热流；云来以后不改策略与重新 APS 的热流、总热量和"
          "均匀性。时序回放：在线引擎逐周期决策，对比中心瞄准、仅用当前 DNI、含 DNI 预测三种策略。", [case.name] if case else [])
    t1, t2 = st.tabs(["单时刻云影对比", "时序回放（在线引擎）"])
    with t1:
        _cloud_compare(case)
    with t2:
        _ops_replay(case)


# --------------------------------------------------------------------------- optics & other pages

def page_optics(case) -> None:
    _hero("模型校验", "光学校验", "蒙特卡洛光线追迹（MCRT）以随机光线独立检查解析光斑模型；功率差、热流图差和峰值统计误差"
          "用于评估模型偏差。也可导出 SolTrace 对标算例，或用暴力求交复核阴影遮挡筛选。")
    t1, t4, t5, t2, t3 = st.tabs(["解析模型与光线追迹", "压力工况复核", "求解器对比", "SolTrace 对标", "遮挡筛选复核"])
    with t4:
        _stress_suite(case)
    with t5:
        _solver_benchmark(case)
    with t1:
        c1, c2, c3, c4 = st.columns(4)
        v_default = _default_time(case) if case is not None else pd.Timestamp("2025-06-21 13:40")
        v_case_key = case.name if case is not None else "invalid"
        d = c1.date_input("日期", value=v_default.date(), key=f"v_date:{v_case_key}")
        tm = c2.time_input("当地时间", value=v_default.time(), key=f"v_time:{v_case_key}", step=300)
        if case is not None:
            _weather_window(case, f"{d} {tm}")
        rays = c3.number_input("每面镜子光线数", value=2000, step=500, key="v_rays")
        seeds = c4.number_input("随机种子数", value=3, step=1, min_value=1, key="v_seeds")
        validation_methods = ["center", "greedy", "kfactor"]
        method = st.selectbox("瞄准算法", validation_methods,
                              format_func=lambda item: CHOICE_LABELS["aps.method"].get(item, item),
                              help=HELP["aps.method"], key="v_method")
        conv = st.checkbox("光线数收敛表（500/1000/2000/4000）", key="v_conv")
        _job_button("val", "运行校验", wf.task_validate, f"{d} {tm}", rays=int(rays), method=method, seeds=int(seeds),
                    convergence_rays=[500, 1000, 2000, 4000] if conv else None)
        _job_error("val")
        if "res_val" in st.session_state:
            r = st.session_state["res_val"]
            s = r["summary"]
            st_ = s["mcrt_statistics"]
            _metrics([("功率相对差（解析/追迹 − 1）", s["power_on_receiver_mw"]["rel_diff"]),
                      ("通量图 NRMSE", s["flux_map_nrmse"]), ("相关系数", s["flux_map_correlation"]),
                      ("追迹峰值标准误 (kW/m²)", round(st_["peak_flux_kw_m2"]["std_error"], 2)),
                      ("峰值格相对标准误", round(st_["relative_std_error_at_peak_cell"], 4))])
            st.caption(f"追迹引擎 {st_['engine']}，种子 {st_['seeds']}，每镜 {st_['rays_per_heliostat']} 条光线，"
                       f"网格 {st_['grid'][0]}×{st_['grid'][1]}；差值方向：{s['difference_direction']}；三图同一网格与色标。")
            st.dataframe(pd.DataFrame(s["efficiency_by_stage"]).T)
            if s.get("convergence"):
                st.dataframe(pd.DataFrame(s["convergence"]), hide_index=True)
            _show_files(r)
    with t2:
        st.write("导出相同镜场几何、太阳位置、镜面姿态和误差参数，并生成 PySolTrace 驱动脚本供独立复核。")
        c1, c2 = st.columns(2)
        t_s = c1.text_input("时刻", "2025-06-21 13:40", key="st_t")
        m_s = c2.selectbox("瞄准", ["center", "greedy"], key="st_m")
        _job_button("st", "导出对标算例", wf.task_soltrace_export, t_s, method=m_s)
        _job_error("st")
        if "res_st" in st.session_state:
            st.code(st.session_state["res_st"]["summary"]["next_step"])
            _show_files(st.session_state["res_st"], images=[])
    with t3:
        st.write("在低太阳高度角、密集镜位、远端镜和边缘瞄准四种工况下，用全对暴力求交复核当前的空间筛选是否漏判。")
        _job_button("shc", "运行复核", wf.task_shading_check)
        _job_error("shc")
        if "res_shc" in st.session_state:
            st.dataframe(pd.DataFrame(st.session_state["res_shc"]["summary"]["cases"]), hide_index=True)


def _spots(case, xyz, aim_az, aim_z, sun_elevation, sun_azimuth):
    """Spot size of every mirror for the aim-point maps (None if it cannot be computed)."""
    from cspaps.simulate import beam_spots

    try:
        if float(sun_elevation) <= 0:
            return None
        return beam_spots(case, xyz, aim_az, aim_z, float(sun_elevation), float(sun_azimuth))
    except Exception:  # noqa: BLE001 - a display aid must never break the result page
        return None


def _pct_num(v, digits: int = 2):
    return None if v is None or (isinstance(v, float) and not np.isfinite(v)) else round(100 * float(v), digits)


def _stress_suite(case) -> None:
    from cspaps.validation import SUITE, SUITE_WHY, SUITE_ZH

    st.write("用同一方案分别跑解析模型与光线追迹，检验四种最容易出错的工况。**物理误差**（解析 − 追迹，同一方案、同一网格）"
             "与**求解差距**（候选瞄准集上的上界与方案目标之差，在解析模型内部计算）分开列出：前者说明模型本身离光线追迹多远，"
             "后者说明算法离该模型下的最好方案多远。")
    with st.expander("四种工况分别检验什么", expanded=False):
        for k in SUITE:
            st.markdown(f"- **{SUITE_ZH[k]}**：{SUITE_WHY[k]}")
    c1, c2, c3 = st.columns(3)
    keys = c1.multiselect("工况", list(SUITE), default=list(SUITE), format_func=lambda k: SUITE_ZH[k], key="vs_keys")
    rays = c2.number_input("每面镜子光线数", value=1000, step=500, min_value=100, key="vs_rays")
    seeds = c3.number_input("随机种子数", value=3, step=1, min_value=2, key="vs_seeds")
    soltrace = st.checkbox("同时导出 SolTrace 对标算例（逐镜 DNI 写成反射率系数）", value=True, key="vs_soltrace")
    _job_button("vsuite", "运行压力工况复核", wf.task_validation_suite, keys=tuple(keys) or None, rays=int(rays),
                seeds=int(seeds), soltrace=soltrace, blockers=[] if keys else ["请至少选择一个工况"])
    _job_error("vsuite")
    if "res_vsuite" not in st.session_state:
        return
    r = st.session_state["res_vsuite"]
    states = r["summary"]["states"]
    worst = max(states, key=lambda x: abs(x["physical"]["power_on_receiver_mw"]["rel_diff"] or 0))
    ok = all(x["physical"]["mcrt_within_limit"] for x in states)
    st.success(f"{len(states)} 个工况中，解析与追迹的功率差最大 {_pct_num(worst['physical']['power_on_receiver_mw']['rel_diff'])}%"
               f"（{worst['label']}）。" + ("光线追迹在所有工况下都确认热流低于限值（均值 + 2 倍标准误）。" if ok else
                                         "注意：有工况的追迹峰值（均值 + 2 倍标准误）超过限值，见下表。"))
    rows = []
    for x in states:
        ph = x["physical"]
        rows.append({
            "工况": x["label"], "时刻": x["time"][:16].replace("T", " "), "太阳高度 (°)": round(x["elevation_deg"], 1),
            "DNI 范围 (W/m²)": f"{x['dni_w_m2']['min']:.0f}–{x['dni_w_m2']['max']:.0f}",
            "功率 解析 (MW)": round(ph["power_on_receiver_mw"]["analytic"], 3),
            "功率 追迹 (MW)": round(ph["power_on_receiver_mw"]["mcrt"], 3),
            "功率差 (%)": _pct_num(ph["power_on_receiver_mw"]["rel_diff"]),
            "追迹功率标准误 (%)": _pct_num(ph["power_on_receiver_mw"]["mcrt_std_error"] / max(ph["power_on_receiver_mw"]["mcrt"], 1e-12)),
            "峰值 解析 (kW/m²)": round(ph["peak_flux_kw_m2"]["analytic"], 1),
            "峰值 追迹 (kW/m²)": round(ph["peak_flux_kw_m2"]["mcrt_mean_map"], 1),
            "峰值差 (%)": _pct_num(ph["peak_flux_kw_m2"]["rel_diff"], 1),
            "峰值/限值 细网格复核": round(ph["peak_to_limit"]["analytic_verified_fine"], 3),
            "峰值/限值 追迹": f"{ph['peak_to_limit']['mcrt_grid']:.3f} ± {ph['peak_to_limit']['mcrt_std_error']:.3f}",
            "热点距离 (m)": round(ph["hotspot"]["distance_m"], 2),
            "网格": "×".join(str(v) for v in ph["grid"]), "种子": ", ".join(str(v) for v in ph["mcrt"]["seeds"]),
            "每镜光线": ph["mcrt"]["rays_per_heliostat"],
        })
    _section(None, "物理误差：解析模型 vs 光线追迹", "差值方向：解析 − 追迹；追迹为多个种子的平均图，峰值取平均图的最大格；"
             "解析图取格心值、追迹图为格内平均，峰值差含这部分离散差异。")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    srows = []
    for x in states:
        so = x["solver"]
        srows.append({"工况": x["label"], "λ_APS": so["lambda_aps"], "方案状态": so["status"],
                      "目标 P − λU (MW)": round(so["objective_mw"], 3),
                      "上界 (MW)": None if so["upper_bound_mw"] is None else round(so["upper_bound_mw"], 3),
                      "求解差距 (%)": _pct_num(so["gap"]), "上界方法": so["bound_method"],
                      "候选范围": "本算例 APS 设置的周向偏移 × 高度层（含散焦）",
                      "散焦镜数": so["n_defocused"], "求解时间 (s)": round(so["solve_time_s"], 2)})
    _section(None, "求解差距：方案目标 vs 候选集上界", "上界对候选集内任何方案都成立；“无遮挡能量上界”在低太阳高度时较松，"
             "差距大并不表示方案差，而是该上界未计入阴影遮挡。")
    st.dataframe(pd.DataFrame(srows), hide_index=True, width="stretch")
    pick = st.selectbox("查看工况的热流图", [x["key"] for x in states],
                        format_func=lambda k: next(x["label"] for x in states if x["key"] == k), key="vs_pick")
    maps = r["maps"][pick]
    grid = build_grid(case.receiver)
    zmax = max(maps["analytic_w_m2"].max(), maps["mcrt_w_m2"].max()) / 1e3
    a, b = st.columns(2)
    with a:
        _chart(receiver_map(case, grid, maps["analytic_w_m2"], "解析模型热流", zmax=zmax), f"vs_a_{pick}")
    with b:
        _chart(receiver_map(case, grid, maps["mcrt_w_m2"], "光线追迹热流（多种子平均）", zmax=zmax), f"vs_m_{pick}")
    _chart(flux_diff_map(case, grid, maps["mcrt_w_m2"], maps["analytic_w_m2"], "解析 − 追迹"), f"vs_d_{pick}")
    x = next(x for x in states if x["key"] == pick)
    if x.get("soltrace_export"):
        st.caption(f"SolTrace 算例：{x['soltrace_export']['folder']}；运行：`{x['soltrace_export']['next_step']}`")
    _show_files(r, images=[])


def _solver_benchmark(case) -> None:
    from cspaps.benchmark import INNER_METHODS, INNER_ZH

    st.write("在相同镜场、日照、AFD 和计算时间下比较瞄准求解器。仅统计通过细网格复核的方案。")
    c1, c2, c3 = st.columns(3)
    budget = c1.number_input("每个方法的时间预算 (s)", value=60, step=10, min_value=5, key="sb_budget_inner")
    n_states = c2.number_input("工况数（夏至正午晴空及云影位置）", value=4, min_value=1, step=1, key="sb_states")
    tighten = c3.checkbox("收紧热流限制使其起作用", value=False, key="sb_tight",
                          help="把所有管屏限值乘以系数，使中心瞄准在夏至正午超限约 30%。")
    factor = None
    if tighten:
        factor = st.slider("限值系数", 0.2, 1.0, 0.6, 0.05, key="sb_factor")
    methods = st.multiselect("方法", list(INNER_METHODS), default=list(INNER_METHODS), key="sb_inner_m",
                             format_func=lambda m: INNER_ZH[m])
    _job_button("sbench", "比较 APS 算法", wf.task_solver_benchmark, "inner", int(n_states), float(budget),
                limit_factor=factor, methods=tuple(methods) or None)
    _job_error("sbench")
    r = st.session_state.get("res_sbench")
    if not r:
        return
    if "inner_summary" in r:
        agg = r["inner_summary"]
        lim = r["summary"].get("limit_factor")
        _section(None, "瞄准算法汇总", f"热流限值 {r['summary']['max_flux_kw_m2']:.0f} kW/m²"
                 + (f"（原值 × {lim:g}）" if lim else "") + "；差距相对于该工况所有方法中最小的有效上界。")
        show = agg.rename(columns={"方法": "方法名", "states": "工况数", "feasible": "可行工况",
                                   "objective_sum_mw": "各工况目标值之和 (MW)",
                                   "mean_gap_to_best_bound": "平均差距", "max_gap_to_best_bound": "最大差距",
                                   "mean_loss_to_best_found": "离最好方案平均损失", "time_s": "总时间 (s)",
                                   "all_within_budget": "都在预算内"})
        st.dataframe(show.drop(columns=["method", "hours_weighted_objective_mwh"], errors="ignore"), hide_index=True, width="stretch")
        with st.expander("逐工况明细"):
            st.dataframe(r["inner"], hide_index=True, width="stretch")
    _show_files(r, images=[])


def page_parameters(case) -> None:
    _hero("算例", "参数设置", "全部输入都在一个 YAML 算例里。按设备与计算任务分组编辑；输入框旁的问号说明含义和单位，"
          "复合列表使用 YAML。拼错的参数名会直接报错，不会被静默忽略。")
    for sec in SECTION_TITLES:
        _section_form(sec)
    with st.expander("高级 · 编辑 APS 参数"):
        original = st.session_state["case_dict"]
        editable = {k: v for k, v in original.items() if k == "name" or k in SECTION_TITLES}
        text = st.text_area("算例 YAML", yaml.safe_dump(editable, allow_unicode=True, sort_keys=False),
                            height=400, key=f"yaml_{st.session_state['ver']}")
        if st.button("应用 YAML"):
            edited = yaml.safe_load(text)
            if not isinstance(edited, dict) or set(edited) - ({"name"} | SECTION_TITLES.keys()):
                st.error("请按上方分组填写 APS 算例参数。")
                return
            preserved = {k: v for k, v in original.items() if k not in editable}
            _load_into_state({**preserved, **edited}, Path(st.session_state["base_dir"]))
            st.rerun()


CHART_NAMES = {  # readable names of archived charts without their own title
    "s_full_flux": "全场叠加热流", "s_full_panels": "各管屏峰值与功率", "s_full_profiles": "周向与高度热流分布",
    "s_rec": "瞄准点叠加图", "s_scene3d": "三维瞄准示意", "s_rec3d": "吸热器近景", "s_field": "镜场与效率",
    "s_waterfall": "功率损失瀑布图", "insp_map": "单镜详情 · 镜场", "insp_3d": "单镜详情 · 全光路",
    "insp_close": "单镜详情 · 镜面近景", "insp_factors": "单镜详情 · 效率链", "insp_spot": "单镜详情 · 光斑位置",
    "mv_flux0": "初始状态的热流", "mv_flux1": "本方案的热流", "mv_aims": "瞄准点移动", "mv_hist": "移动距离分布",
    "pareto_chart": "功率–均匀度权衡曲线", "replay_site_preview": "镜场预览",
}
CHART_PREFIXES = (("ops_field_", "回放 · 镜场 DNI"), ("ops_rec_", "回放 · 吸热器热流"), ("tl_", "回放 · 峰值时间线"),
                  ("pareto_", "权衡曲线"), ("cert_", "最优性证书"), ("fv_", "正式排名"), ("cc_", "云影对比"))


def _history_payload(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in (".yaml", ".yml"):
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as arrays:
            return pd.DataFrame([{"数组": name, "形状": " × ".join(map(str, arrays[name].shape)),
                                  "类型": str(arrays[name].dtype)} for name in arrays.files])
    return None


def _history_run_detail(run: pd.Series, task_names: dict[str, str]) -> None:
    directory = Path(run["path"])
    task = str(run["task"])
    run_key = hashlib.sha1(str(directory).encode()).hexdigest()[:12]
    metadata_path = directory / "run.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
    _section(None, f"{task_names.get(task, task)} · {directory.name}",
             f"{run['case']} · {run.get('finished') or '完成时间未知'} · {run.get('status') or '状态未知'} · "
             f"耗时 {_format_number(metadata.get('runtime_s'), 1)} s")

    # Old benchmarks can contain a layout search, so only replay explicit APS benchmarks.
    replayable = task in task_names and (task != "solver_benchmark" or
                                         (metadata.get("arguments") or {}).get("part") == "inner")
    if task == "realtime" and (directory / "realtime_frames.npz").is_file():
        cached = st.session_state.get("history_realtime")
        if not cached or cached.get("run_dir") != directory:
            try:
                st.session_state["history_realtime"] = wf.load_realtime_run(directory)
            except Exception as exc:  # noqa: BLE001 - old archives can lack a complete frame set
                st.error(f"无法恢复实时回放：{exc}")
        restored = st.session_state.get("history_realtime")
        if restored and restored.get("run_dir") == directory:
            st.markdown("**时序仿真回放**")
            _ops_replay(load_case(directory / "inputs_case.yaml"), historical=restored)
    elif replayable:
        job_key = f"history_replay_{run_key}"
        if st.button("按冻结参数重新计算（结果另存为一次新运行）", key=f"start_{job_key}",
                     disabled=st.session_state.get(f"job_{job_key}") is not None):
            st.session_state[f"job_{job_key}"] = Job(wf.replay_run, directory, RESULTS, progress=True, cancel=True)
            st.rerun()
        if f"job_{job_key}" in st.session_state:
            _job_status(job_key)
        _job_error(job_key)
        replay = st.session_state.get(f"res_{job_key}")
        if replay:
            st.success(f"已按冻结参数复算，结果另存为新运行：{replay['run_dir']}。在列表里选它即可查看。")

    charts_dir = directory / "visualizations"
    index_path = charts_dir / "index.json"
    charts = []
    if index_path.is_file():
        try:
            charts = json.loads(index_path.read_text(encoding="utf-8")).get("charts", [])
        except (OSError, ValueError):
            st.warning("交互图目录索引损坏，可以从冻结输入重新计算以恢复图表。")
    if charts:
        def chart_label(entry):
            key = str(entry["key"])
            name = CHART_NAMES.get(key) or next((v for k, v in CHART_PREFIXES if key.startswith(k)), None)
            title = str(entry.get("title") or "")
            text = name or (title if title and title != key else key)
            return text + (f" · {title}" if name and title and title != key else "")

        labels = [chart_label(entry) for entry in charts]
        selected = st.selectbox("交互图表", range(len(charts)), format_func=lambda index: labels[index],
                                key=f"history_chart_{run_key}")
        entry = charts[selected]
        chart_path = charts_dir / entry["file"]
        try:
            with gzip.open(chart_path, "rt", encoding="utf-8") as stream:
                figure_json = stream.read()
            import plotly.io as pio

            # Streamlit's own plotly bundle: works without internet (a CDN script would not on a plant network)
            st.plotly_chart(pio.from_json(figure_json), theme=None, config=PLOTLY_CONFIG,
                            key=f"history_figure_{run_key}_{selected}")
        except (OSError, ValueError, KeyError) as exc:
            st.error(f"无法读取交互图：{exc}")
        with st.expander("交互图表归档"):
            st.dataframe(pd.DataFrame([{"序号": i + 1, "图表": label} for i, label in enumerate(labels)]),
                         hide_index=True)

    pngs = sorted(directory.rglob("*.png"))
    if pngs:
        st.markdown("**静态分析图**")
        image_tabs = st.tabs([str(path.relative_to(directory)) for path in pngs])
        for tab, path in zip(image_tabs, pngs):
            with tab:
                st.image(str(path), width="stretch")

    all_data_files = sorted(path for path in directory.rglob("*") if path.is_file() and path != index_path
                            and path.suffix.lower() in {".csv", ".json", ".yaml", ".yml", ".npz"})
    if all_data_files:
        st.markdown("**保存的结果数据**")
        groups = {
            "数据表": [path for path in all_data_files if path.suffix.lower() == ".csv"],
            "结果与配置": [path for path in all_data_files if path.suffix.lower() in {".json", ".yaml", ".yml"}],
            "数组数据包": [path for path in all_data_files if path.suffix.lower() == ".npz"],
        }
        groups = {name: paths for name, paths in groups.items() if paths}
        group = st.selectbox("数据类型", list(groups), key=f"history_data_group_{run_key}")
        data_files = groups[group]
        relative_names = [str(path.relative_to(directory)) for path in data_files]
        data_name = st.selectbox("数据文件", relative_names, key=f"history_data_{run_key}")
        data_path = directory / data_name
        payload = _history_payload(data_path)
        if isinstance(payload, pd.DataFrame):
            st.dataframe(payload, hide_index=True, width="stretch", height=420)
        elif payload is not None:
            st.json(payload, expanded=False)
        st.download_button("下载所选数据文件", data_path.read_bytes(), file_name=data_path.name,
                           key=f"history_download_{run_key}_{safe_filename(data_name)}")

    if (directory / "inputs_case.yaml").is_file():
        with st.expander("本次输入参数"):
            st.code((directory / "inputs_case.yaml").read_text(encoding="utf-8"), language="yaml")
        if st.button("载入这次运行的输入参数", key=f"history_load_case_{run_key}"):
            _load_into_state(yaml.safe_load((directory / "inputs_case.yaml").read_text(encoding="utf-8")), directory,
                             {"kind": "run", "path": str(directory)})
            st.rerun()


def page_runs(case) -> None:
    _hero("可追溯", "运行记录", "每次仿真的输入、图表、表格和逐镜结果都可从运行目录恢复。选择历史运行以完整浏览或复算。")
    task_names = {"snapshot": "单时刻基准", "aps": "APS 瞄准优化", "realtime": "云影回放",
                  "uniformity": "均匀受热分析", "validate": "光线追迹校验", "pareto": "功率–均匀度曲线",
                  "soltrace_export": "SolTrace 对标导出", "shading_check": "遮挡筛选复核",
                  "aps_refinement": "瞄准点加密", "cloud_compare": "云影对比",
                  "validation_suite": "压力工况复核", "solver_benchmark": "求解器对比",
                  "fetch_weather": "下载气象数据"}
    runs = wf.list_runs(RESULTS)
    runs = runs[runs["task"].isin(task_names)]
    # Historical reports of other optimizer types stay on disk.
    runs = runs[~((runs["task"] == "solver_benchmark") &
                  runs["path"].map(lambda path: (Path(path) / "layout_benchmark.csv").exists()))]
    if runs.empty:
        st.info("还没有 APS 运行记录")
        return
    status_names = {"done": "已完成", "ok": "约束通过", "margin_reduced": "用到安全裕度", "infeasible": "不可执行",
                    "uniformity_infeasible": "均匀度未达标", "capacity_shortfall": "场地容量不足",
                    "constraint_violation": "几何约束不满足"}
    task_filter = st.multiselect("仿真任务", sorted(runs["task"].dropna().unique()),
                                 format_func=lambda task: task_names.get(task, task),
                                 default=sorted(runs["task"].dropna().unique()), key="history_task_filter")
    visible = runs[runs["task"].isin(task_filter)].reset_index(drop=True)
    if visible.empty:
        st.info("没有符合筛选条件的仿真")
        return
    shown = visible.drop(columns=["path"]).rename(
        columns={"case": "算例", "run": "运行编号", "task": "仿真任务", "status": "状态", "finished": "完成时间"})
    shown["仿真任务"] = shown["仿真任务"].map(lambda value: task_names.get(value, value))
    shown["状态"] = shown["状态"].map(lambda value: status_names.get(value, value))
    shown["完成时间"] = shown["完成时间"].map(lambda value: str(value)[:19].replace("T", " ") if value else "—")
    selected = st.selectbox("选择要回看的仿真", range(len(visible)),
                            format_func=lambda index: f"{shown.iloc[index]['完成时间']} · "
                                                       f"{shown.iloc[index]['算例']} · {shown.iloc[index]['仿真任务']} · "
                                                       f"{shown.iloc[index]['运行编号']}", key="history_run_pick")
    st.dataframe(shown, hide_index=True, width="stretch", height=220)
    _history_run_detail(visible.iloc[selected], task_names)


GPU_ERROR_ZH = {
    "no_cupy": "没有安装 CuPy：在本机运行 pip install -e \".[gpu]\"（CUDA 12 驱动；CUDA 11 驱动装 cupy-cuda11x），然后重启界面。",
    "no_driver": "CuPy 已安装，但找不到可用的 NVIDIA 驱动（或驱动版本与 CuPy 不匹配）：先确认 nvidia-smi 能列出显卡。",
    "no_device": "驱动正常，但没有可用的 NVIDIA 显卡（检查 CUDA_VISIBLE_DEVICES 是否把卡都屏蔽了）。",
}


def _gpu_model(d: dict) -> str:
    return f"{d['name'].replace('NVIDIA ', '').replace('GeForce ', '')} · {d['memory_gb']:g} GB"


def _gpu_models_text(devs: list[dict]) -> str:
    """"8 × RTX 2080 Ti · 11 GB" when the cards are alike, else one line per card."""
    models = [_gpu_model(d) for d in devs]
    if len(set(models)) == 1:
        return f"{len(models)} × {models[0]}"
    return "；".join(f"GPU {d['id']}：{m}" for d, m in zip(devs, models))


@st.cache_data(show_spinner=False, max_entries=8)
def _field_size(case_yaml: str, base_dir: str) -> int | None:
    """Mirrors of the loaded case's field (for the memory estimate of the compute resources)."""
    try:
        return int(build_field(case_from_dict(yaml.safe_load(case_yaml), base_dir=base_dir)).n)
    except Exception:  # noqa: BLE001 - incomplete case: no estimate
        return None


def _memory_estimate() -> tuple[int | None, int | None, int | None]:
    """(mirrors, aim problem bytes per process, certificate model bytes) of the loaded case."""
    from cspaps.aps import CERTIFICATE_BYTES_PER_CANDIDATE, candidate_count, problem_memory_bytes

    case, _ = _case()
    if case is None:
        return None, None, None
    n = _field_size(yaml.safe_dump(st.session_state["case_dict"], allow_unicode=True), st.session_state["base_dir"])
    if not n:
        return None, None, None
    k = candidate_count(case.aps)
    return n, problem_memory_bytes(n, k), n * k * CERTIFICATE_BYTES_PER_CANDIDATE


def _workers_now() -> int:
    """Resource preference shared by APS requests in this session."""
    from cspaps.parallel import n_workers

    try:
        return n_workers(int(os.environ.get("CSPAPS_WORKERS", 1)))
    except Exception:  # noqa: BLE001
        return 1


def _device_summary() -> str:
    """What the calculations run on, in one line (sidebar, next to every start button, running jobs)."""
    from cspaps import backend

    gpus = backend.selected_gpus()
    w = _workers_now()
    if gpus:
        return f"GPU {'、'.join(map(str, gpus))}（{len(gpus)} 张）+ CPU {w} 个进程"
    return f"仅 CPU，{w} 个进程"


def _resources() -> None:
    """Compute resources: CPU / GPU, which GPUs, how many processes -- always visible in the sidebar."""
    from cspaps import backend
    from cspaps.memguard import reserve_floor, reserve_percent
    from cspaps.parallel import available_cpus, cpu_count, memory_bytes, memory_cap, reserved_cpus

    inv = backend.gpu_inventory()
    devs = inv["devices"]
    cpus = cpu_count()
    mem = memory_bytes()
    with st.container(border=True):
        st.markdown("**⚡ 计算资源**")
        st.caption(f"本机可用 CPU {cpus} 个" + (f" · 内存可用 {mem[0] / 2 ** 30:.0f} / {mem[1] / 2 ** 30:.0f} GB" if mem else "")
                   + f" · 检测到 NVIDIA GPU {len(devs)} 张")
        if devs:
            ids = [d["id"] for d in devs]
            st.caption(_gpu_models_text(devs))
            current = backend.selected_gpus()
            mode = st.radio("计算设备", ["gpu", "cpu"], index=0 if current else 1, horizontal=True, key="compute_device",
                            format_func={"gpu": "GPU 加速", "cpu": "仅 CPU"}.get,
                            help="GPU 加速：光斑核、细网格复核、热流图、阴影遮挡和均匀度局部搜索在显卡上算；"
                                 "结果与 CPU 相差在舍入以内，比较方案时请使用同一计算设备。")
            chosen = []
            if mode == "gpu":
                chosen = st.multiselect("使用哪些显卡", ids, default=current or ids, format_func=lambda i: f"GPU {i}",
                                        key="gpu_ids",
                                        help="工作进程按顺序轮流分到选中的卡上，同一张卡上的进程平分显存。")
                if not chosen:
                    st.warning("没有选中显卡，按仅 CPU 计算。")
                search = st.checkbox("均匀度局部搜索也在 GPU 上", key="gpu_search",
                                     value=os.environ.get("CSPAPS_GPU_SEARCH", "1") != "0",
                                     help="两万面镜时它约占 CPU 时间的三成。显卡同时驱动桌面且有看门狗时可关掉，"
                                          "其余 GPU 计算不受影响。")
                os.environ["CSPAPS_GPU_SEARCH"] = "1" if search else "0"
            if sorted(chosen) != sorted(current):
                backend.set_resources(sorted(chosen) if chosen else 0)
                st.rerun()
        else:
            st.caption("当前：仅 CPU。" + GPU_ERROR_ZH.get(inv["error"], ""))
            if inv.get("detail"):
                with st.expander("检测详情"):
                    st.code(inv["detail"])
        reserve = st.number_input("给系统留几个 CPU", min_value=0, max_value=max(0, cpus - 1), value=reserved_cpus(cpus),
                                  step=1, key="reserve_cpus",
                                  help="这些核留给桌面、浏览器和其他程序，计算时电脑不会卡死。默认约 15%。")
        if int(reserve) != reserved_cpus(cpus):
            os.environ["CSPAPS_RESERVE_CPUS"] = str(int(reserve))
            st.rerun()
        with st.expander("内存与显存余量"):
            ram_reserve = st.number_input("系统内存预留（%）", min_value=0, max_value=100, step=1,
                                          value=reserve_percent(), key="reserve_ram_pct",
                                          help="至少预留 2 GiB。进程池与大模型分配使用同一余量。")
            if ram_reserve != reserve_percent():
                os.environ["CSPAPS_RESERVE_RAM_PCT"] = str(ram_reserve)
            if devs:
                gpu_reserve = st.number_input("每张显卡显存预留（%）", min_value=1, max_value=99, step=1,
                                              value=backend.gpu_reserve_percent(), key="reserve_vram_pct",
                                              help="同一张显卡上的进程平分余下的显存预算。")
                if gpu_reserve != backend.gpu_reserve_percent():
                    os.environ["CSPAPS_RESERVE_VRAM_PCT"] = str(gpu_reserve)
        avail = available_cpus()
        w_now = _workers_now()
        w = st.number_input("并行进程数（同时求解的工况数）", min_value=1, max_value=max(cpus, w_now), value=w_now, step=1,
                            key=f"n_workers:{st.session_state.get('ver', 0)}",  # follows the loaded case
                            help=f"建议不超过 {avail}（可用 CPU 减去留给系统的 {int(reserve)} 个）。串行搜索在 CPU 核上跑，"
                                 "显卡负责各进程的光斑核，所以进程数按 CPU 核数取，不按显卡数取。")
        if int(w) > avail:
            st.warning(f"{int(w)} 个进程超过了留出余量后的 {avail} 个 CPU，计算时电脑可能变卡。")
        from cspaps.parallel import worker_memory_bytes

        n_field, per_aim, cert = _memory_estimate()
        per = worker_memory_bytes(per_aim)
        cap = memory_cap(int(w), per_aim)
        if n_field:
            st.caption(f"当前镜场 {n_field:,} 面：每个进程求解时约占 {per / 2 ** 30:.1f} GB 内存；最优性证书另需约 "
                       f"{cert / 2 ** 30:.0f} GB，多个进程同时要时按剩余内存排队，内存不够就跳过证书，不会把电脑内存用光。")
        if mem is not None and cap < int(w):
            st.caption(f"按当前可用内存，最多同时启动 {cap} 个进程（每个按 {per / 2 ** 30:.1f} GB 估计，"
                       f"预留 {reserve_floor(mem[1]) / 2 ** 30:.1f} GiB 系统内存）。")
        if int(w) != w_now:
            os.environ["CSPAPS_WORKERS"] = str(int(w))  # the depths use it too
            st.session_state["ver"] += 1
            st.rerun()
        gpus = backend.selected_gpus()
        st.caption(f"将使用：{_device_summary()}。计算进程以较低优先级运行，前台操作不受影响"
                   + (f"，每张显卡预留 {backend.gpu_reserve_percent()}% 显存。" if gpus else "。"))
        if gpus and w > len(gpus):
            st.caption(f"每张卡约 {-(-int(w) // len(gpus))} 个进程：建议先在本机运行 `nvidia-cuda-mps-control -d`，"
                       "让它们的显卡计算同时进行。")


def _rel(path: Path) -> str:
    for base in (ROOT, Path.cwd()):
        try:
            return str(path.resolve().relative_to(base.resolve()))
        except ValueError:
            continue
    return str(path)


def _case_candidates() -> list[Path]:
    """Case YAMLs on this computer: the ``cases`` folders of the repository and of the working directory."""
    roots, seen, out = [ROOT / "cases", Path.cwd() / "cases"], set(), []
    for root in roots:
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*.y*ml")):
            r = p.resolve()
            if "hami_phase1" in p.parts or "wrong_site" in p.parts:
                continue
            if p.suffix.lower() in (".yaml", ".yml") and r not in seen and "test_results" not in p.parts:
                seen.add(r)
                out.append(p)
    return out[:300]


def _case_in(folder: Path) -> Path | None:
    """The case YAML of a folder: case.yaml, else the only YAML (shallowest first)."""
    found = sorted((p for p in folder.rglob("*.y*ml") if p.suffix.lower() in (".yaml", ".yml")),
                   key=lambda p: (len(p.parts), p.name != "case.yaml", str(p)))
    named = [p for p in found if p.name == "case.yaml"]
    return named[0] if named else (found[0] if found else None)


def _open_case_file(path: Path, kind: str = "folder") -> str | None:
    """Load a case YAML from disk with its own folder as the base of its relative paths; error text or None."""
    path = Path(path).expanduser()
    if path.is_dir():
        found = _case_in(path)
        if found is None:
            return f"{path} 里没有算例 YAML"
        path = found
    if not path.is_file():
        return f"找不到文件 {path}"
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return f"无法读取 {path}：{exc}"
    if not isinstance(data, dict):
        return f"{path} 不是算例 YAML"
    _load_into_state(data, path.parent, {"kind": kind, "path": str(path)})
    return None


def _safe_extract(zip_path: Path, dest: Path) -> None:
    """Extract a ZIP into ``dest``; members that would land outside it are skipped."""
    import zipfile

    root = dest.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for m in zf.infolist():
            target = (dest / m.filename).resolve()
            if m.is_dir() or not str(target).startswith(str(root) + os.sep):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(m) as src, open(target, "wb") as out:
                out.write(src.read())


def _save_case_upload(files) -> Path:
    """Uploaded case files (YAML + CSVs, or ZIPs of a case folder) into one folder; returns the folder."""
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode("utf-8"))
        h.update(f.getvalue())
    folder = UPLOADS / f"case_{h.hexdigest()[:16]}"
    folder.mkdir(parents=True, exist_ok=True)
    for f in files:
        path = folder / Path(f.name).name
        path.write_bytes(f.getvalue())
        if path.suffix.lower() == ".zip":
            _safe_extract(path, folder)
    return folder


def _case_loader() -> None:
    """Open a case so that the files it refers to are found: from a folder on this computer, or uploaded together
    with its files (paths in a case YAML are relative to the YAML's folder)."""
    with st.container(border=True):
        st.markdown("**📂 载入算例**")
        cands = _case_candidates()
        labels = {str(p): _rel(p) for p in cands}
        pick = st.selectbox("本机已有的算例", ["", *labels], key="case_pick",
                            format_func=lambda v: "选择一个算例…" if not v else labels[v],
                            help="从算例所在的文件夹打开：YAML 里引用的镜场坐标、气象等相对路径都能找到。")
        typed = st.text_input("或输入算例 YAML（或所在文件夹）的完整路径", key="case_path",
                              placeholder="/data/aksai_field_test_2026/case.yaml")
        if st.button("打开", key="open_case", disabled=not (pick or typed.strip()), width="stretch"):
            err = _open_case_file(Path(typed.strip()) if typed.strip() else Path(pick))
            if err:
                st.error(err)
            else:
                st.rerun()
        ups = st.file_uploader("或上传：YAML 连同它引用的 CSV 一起选中，或整个算例文件夹的 ZIP",
                               type=["yaml", "yml", "csv", "json", "zip", "epw", "txt"], accept_multiple_files=True,
                               key="case_upload")
        sig = tuple((u.name, u.size) for u in ups or [])
        if sig and st.session_state.get("loaded_upload") != sig:
            st.session_state["loaded_upload"] = sig
            folder = _save_case_upload(ups)
            target = _case_in(folder)
            if target is None:
                st.error("上传的文件里没有算例 YAML。")
            else:
                err = _open_case_file(target, kind="upload")
                if err:
                    st.error(err)
                else:
                    st.rerun()
        if st.button("恢复阿克塞演示算例", key="restore_demo", width="stretch"):
            _load_into_state(yaml.safe_load(DEFAULT_CASE.read_text(encoding="utf-8")), DEFAULT_CASE.parent,
                             {"kind": "demo", "path": str(DEFAULT_CASE)})
            st.rerun()


def _missing_files_panel() -> None:
    """Files the case refers to that are not there: say which and where, and take them as an upload."""
    try:
        case = case_from_dict(copy.deepcopy(st.session_state["case_dict"]), base_dir=st.session_state["base_dir"])
    except Exception:  # noqa: BLE001 - an invalid case is reported elsewhere
        return
    missing = [item for item in case.missing_files() if not item[0].startswith("scenarios.")]
    if not missing:
        return
    base = Path(st.session_state["base_dir"])
    lines = "；".join(f"{FILE_LABEL_ZH.get(k, k)} `{v}`（应在 {p}）" for k, v, p in missing)
    st.error(f"算例 {case.name} 引用的文件找不到：{lines}。算例 YAML 里的相对路径按 YAML 所在的文件夹查找，"
             "单独上传 YAML 时这些文件没有一起上传。")
    uploaded = base.resolve().is_relative_to(UPLOADS.resolve()) if base.exists() else True
    if uploaded:
        extra = st.file_uploader("补充缺少的文件（文件名与 YAML 里写的一致）", accept_multiple_files=True,
                                 key=f"missing_{st.session_state['ver']}")
        if extra:
            want = {p.name: p for _, _, p in missing}
            for f in extra:
                dest = want.get(Path(f.name).name, base / Path(f.name).name)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(f.getvalue())
            st.session_state["ver"] += 1
            st.rerun()
        st.caption("也可以：在左侧“载入算例”里直接打开本机的算例文件夹；或把 YAML 和这些文件一起选中重新上传；"
                   "或把整个算例文件夹压缩成 ZIP 上传。")
    else:
        st.caption(f"把这些文件放到 {base}，或在「参数设置」里改成正确的路径（可写绝对路径）。")


def main() -> None:
    st.set_page_config(page_title="CSP-APS · 镜场瞄准优化", page_icon="☀", layout="wide",
                       initial_sidebar_state="expanded")
    from cspaps.memguard import prefer_oom_kill

    prefer_oom_kill(500)  # out of memory: end this program (its workers first), not the desktop
    _apply_theme()
    if "case_dict" not in st.session_state:
        path = _initial_case_path()
        demo = path.resolve() == DEFAULT_CASE.resolve()
        _load_into_state(yaml.safe_load(path.read_text(encoding="utf-8")), path.parent,
                         {"kind": "demo" if demo else "folder", "path": str(path)})
    if st.session_state.get("page") not in PAGES:
        st.session_state["page"] = PAGES[0]
    with st.sidebar:
        st.markdown('<div class="cs-brand"><span class="cs-logo" aria-hidden="true"></span>'
                    '<div><div class="name">CSP-APS</div><div class="sub">HELIOSTAT AIMING</div></div></div>',
                    unsafe_allow_html=True)
        st.markdown('<div style="height:.4rem"></div>', unsafe_allow_html=True)
        page = st.radio("工作区", PAGES, key="page", format_func=PAGE_LABELS.get, label_visibility="collapsed")
        st.divider()
        case, err = _case()
        if case is not None:
            u = case.uniformity
            goal = ("功率优先" if not u.enabled else
                    (f"二维 CV ≤ {u.max_cv:g}" if u.mode == "cv_limit" else f"均匀度权重 λ = {u.weight:g}"))
            st.markdown(
                f'<div class="cs-side-card"><b>当前算例</b>　{escape(case.name)}<br>'
                f'{case.site.latitude:.3f}°N · {case.site.longitude:.3f}°E · {escape(case.site.timezone)}<br>'
                f'吸热器 Ø{case.receiver.diameter:g} × {case.receiver.height:g} m · {case.receiver.n_panels} 管屏<br>'
                f'AFD {case.receiver.max_flux_kw_m2:g} kW/m² · 瞄准目标 {escape(goal)}</div>',
                unsafe_allow_html=True)
            st.download_button("保存当前参数 (YAML)", case.to_yaml().encode("utf-8"), file_name=f"{case.name}.yaml")
        else:
            st.error(err)
        _case_loader()
        _resources()
        st.caption(f"结果目录 {RESULTS}")
    if case and case.name == "hami_phase1":
        st.info("哈密一期使用专用扇区求解器，联动复核 AFD、两路串联盐温和整镜投撤。请在项目目录运行 cspaps gui。")
        st.link_button("打开本机哈密 APS", "http://localhost:8765/")
        return
    _missing_files_panel()
    {"总览": page_overview, "瞄准优化": page_aps, "云影回放": page_replay,
     "光学校验": page_optics, "参数设置": page_parameters, "运行记录": page_runs, "方法与理论": page_theory}[page](case)


# Streamlit runs this script with __name__ == "__main__"; anything else that executes the file (an import, a
# multiprocessing worker re-running the main module as "__mp_main__") must not draw the GUI.
if __name__ == "__main__":
    main()
