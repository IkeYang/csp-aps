#!/usr/bin/env python3
"""Reproduce the Hami APS review figure and scenario summaries from the solver tables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

from cspaps.hami_files import result_digest, REPLAY_FILES

DEFAULT = Path(__file__).resolve().parents[1] / "results" / "hami_aps"
BLUE, GREEN, ORANGE, GREY, INK = "#0072B2", "#009E73", "#D55E00", "#708597", "#152f44"


def integrate(values, seconds):
    return float(np.sum(np.diff(seconds)*(values[1:]+values[:-1])*.5)/3600.)


def summary(d):
    delta = (d.dynamic_mw - d.static_mw).to_numpy()
    t = d.seconds.to_numpy()
    static = integrate(d.static_mw.to_numpy(), t)
    gain = integrate(delta, t)
    return dict(frames=len(t), panel=d.panel.iloc[0], moves=int(d.setpoint_moved.sum()),
                joint_pass=int(d.dynamic_joint_pass.sum()), baseline_pass=int(d.static_joint_pass.sum()),
                max_fine_afd_ratio=float(d.dynamic_fine_afd_ratio.max()),
                hottest_outlet_c=float(d.dynamic_interval_peak_c.max()),
                max_inventory_peak_c=float(d.dynamic_inventory_peak_c.max()),
                max_mask_changes=int(d.dynamic_mask_changes.max()),
                max_gain_mw=float(max(delta)), max_gain_at_s=int(t[np.argmax(delta)]),
                min_gain_mw=float(min(delta)), fixed_heat_mwh=static, dynamic_heat_mwh=static+gain,
                gain_mwh=gain, gain_percent=100*gain/static if static else None)


def plot(folder):
    with np.load(folder / "replay.npz") as bundle:
        if result_digest(folder, REPLAY_FILES) != str(bundle["digest"]):
            raise ValueError("工况与回放数据不同步")
    meta = json.loads((folder / "case.json").read_text())
    rows = pd.read_csv(folder / "dynamic.csv")
    static = pd.read_csv(folder / "static_comparison.csv").set_index("strategy")
    panel = rows.panel.iloc[0]
    branch = next(k for k, v in meta["paths"].items() if panel in v)
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Noto Sans CJK SC", "Noto Sans CJK JP", "Microsoft YaHei", "SimHei",
                             "PingFang SC", "Source Han Sans CN") if f in fonts), "sans-serif")
    mpl.rcParams.update({"font.family": font, "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False,
                         "axes.edgecolor": "#ccd8e0", "axes.labelcolor": INK,
                         "ytick.color": GREY, "xtick.color": GREY, "axes.unicode_minus": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "lines.linewidth": 1.8,
                         "legend.frameon": False, "legend.fontsize": 9})
    fig, axs = plt.subplots(7, 2, sharex=True, sharey="row", figsize=(13., 13.8))
    fig.subplots_adjust(left=.138, right=.96, top=.842, bottom=.095, hspace=.245, wspace=.13)
    fig.text(.043, .95, "哈密一期  /  扇区瞄准与串联盐路响应", color=INK, size=21, weight="bold")
    fig.text(.043, .918, f'{meta["time"][:16].replace("T", " ")} 北京时间    ·    初始 DNI {meta["dni"]:g} W/m²'
             f'    ·    {panel} 调度    ·    {meta["mirrors"]:,} 面定日镜    ·    静态 APS {static.at["aps","absorbed_mw"]:.2f} MW'
             f'    ·    居中 {static.at["center","absorbed_mw"]:.2f} MW', size=11, color=GREY)
    labels = ["扇区透过率\n%", "相对起点高度\nm", f"{branch} 路流量\nkg/s", "散焦镜数\n面",
              "峰值 / AFD\n%", "最高出口盐温\n°C", "吸收功率差\nMW"]
    results = {}
    for col, (name, title) in enumerate([("moving", "移动云影"), ("sudden", "突发云散")]):
        d = rows[rows.scenario == name].sort_values("seconds")
        results[name] = s = summary(d)
        ax = axs[:,col]
        t = d.seconds.to_numpy()/60
        ax[0].set_title(title + f'     /     调点 {s["moves"]} 次', pad=17, loc="left", color=INK, weight="bold")
        for j, a in enumerate(ax):
            a.grid(axis="y", color="#deeaef", lw=.8)
            a.set_axisbelow(True)
            a.tick_params(axis="both", length=0, pad=6)
            a.set_xticks(np.arange(0,12))
            a.set_xlim(0, t[-1])
            if not col:
                a.set_ylabel(labels[j], ha="left", rotation=0, va="center", fontsize=10)
                a.yaxis.set_label_coords(-.275, .5)
            if name == "sudden":
                shadow = t[d.cloud_active.to_numpy()]
                a.axvspan(shadow[0], shadow[-1]+meta["dt_s"]/60, color=BLUE, alpha=.048)
                a.axvline(shadow[-1]+meta["dt_s"]/60, c=GREY, lw=1, ls=":")
        ax[0].step(t, 100*d.transmittance, where="post", color=BLUE)
        ax[0].set_ylim(0, 110)
        ax[0].set_yticks([0, 50, 100])
        ax[1].step(t, d.z_m-d.base_z_m, where="post", color=GREEN)
        ax[1].margins(y=.15)
        ax[2].plot(t, d[f"requested_{branch.lower()}_kg_s"], color=ORANGE, ls="--", label="请求流量")
        ax[2].plot(t, d[f"flow_{branch.lower()}_kg_s"], color=BLUE, label="模拟流量")
        ax[2].legend(loc="lower left" if not col else "lower right", ncol=2, columnspacing=1)
        ax[3].step(t, d.dynamic_defocused_mirrors, color=BLUE, where="post")
        ax[3].set_ylim(0, max(1., 1.1*rows.dynamic_defocused_mirrors.max()))
        threshold = 100*(1-meta["margin"])
        ax[4].axhline(threshold, color=ORANGE, ls="--", lw=1.4)
        ax[4].plot(t, 100*d.dynamic_fine_afd_ratio, color=GREEN)
        ax[4].set_ylim(min(93., 100*rows.dynamic_fine_afd_ratio.min()-.25), threshold+.35)
        ax[5].axhline(565., color=ORANGE, ls="--", lw=1.4)
        ax[5].fill_between(t, d.dynamic_interval_peak_c, d.dynamic_inventory_peak_c, color=BLUE, alpha=.16)
        ax[5].plot(t, d.dynamic_interval_peak_c, color=BLUE)
        ax[5].plot(t, d.dynamic_inventory_peak_c, color=BLUE, ls=":", lw=1.)
        if name == "sudden":
            peak = d.dynamic_defocused_mirrors.idxmax()
            ax[3].annotate(f'{int(d.loc[peak,"dynamic_defocused_mirrors"]):,} 面',
                           (d.loc[peak,"seconds"]/60, d.loc[peak,"dynamic_defocused_mirrors"]),
                           xytext=(57, 0), textcoords="offset points", va="center", color=INK)
        ax[6].axhline(0., color=GREY, lw=.75)
        ax[6].plot(t, d.dynamic_mw-d.static_mw, color=GREEN)
        ax[6].text(.01, .86, f'累计 {s["gain_mwh"]*1000:+.1f} kWh（热）', transform=ax[6].transAxes,
                   color=INK, va="top", fontsize=10)
        ax[6].set_xlabel("回放时间  /  min", labelpad=8)
    fig.text(.043, .039, "功率差为动态 APS 减去固定起始点，泵流量及撤镜规则相同。盐温实线为 2 吨基准，点线为五档最高值。", color=INK, fontsize=10)
    fig.text(.043, .018, f'合成云影，非现场记录。入射 AFD 暂取 {meta["incident_afd_kw_m2"]:g} kW/m²，'
             f'橙色水平虚线为 {threshold:g}% AFD 和 565°C 出口试算边界。', color=GREY, fontsize=10)
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"APS-comparison.{ext}", dpi=300)
    plt.close(fig)
    (folder / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT)
    plot(parser.parse_args().input)
