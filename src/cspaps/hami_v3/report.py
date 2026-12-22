"""Produce the bilingual identifiers, Chinese reading report and meeting material from actual runs."""
from __future__ import annotations
from html import escape
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import pandas as pd

from .common import ROOT, OUT, BASE, NOTE, csv_out, sha
from .jobs import read
from .catalog import build_index, manifest, data
from .afd import resolve, preset, metrics
from .event_audit import integrate_power
from .figures import FILES, make_figures
from .recovery_ui import adjacent as adjacent_tests


def fmt(x, digits=3):
    if x is None or pd.isna(x):
        return "—"
    return f"{x:,.{digits}f}"


def pct(x,n=2):
    return fmt(x*100,n)+"%" if not pd.isna(x) else "—"


def yn(flag):
    return "通过" if flag else "未通过"


def table(header, rows):
    def row(cells):
        return "| "+" | ".join(str(x).replace("|"," / ").replace("\n"," ") for x in cells)+" |"
    return "\n".join([row(header),row(["---"]*len(header)),*(row(r) for r in rows)])


def checks():
    p=data("profile_five_points")
    l=data("dual_check")
    a=resolve(preset(state_modifier="combined")).query("E1",.5,temp=427.5,flow=213.4)
    s=read(OUT/"baseline_summary.json")
    pairs=pd.read_csv(OUT/"E1"/"E1-B00"/"trials.csv")
    m=data("power_matrix")
    row=m.groupby(["experiment","source"]).destination.sum(min_count=1)
    col=m.groupby(["experiment","panel"]).origin.sum(min_count=1)
    h=data("hotspot_sources").query("experiment=='B00-hold' and grid=='384×96' and metric=='q'").iloc[0]
    energy=integrate_power(np.array([0.,15.]),np.array([300.,300.]))
    first=p[(p.scenario=="S3-P0")&(p.u==.5)].iloc[0]
    v=p[(p.scenario=="S3-P3")&(p.u==.5)].iloc[0]
    vals=p.groupby("scenario").physical_mean.first()
    two=pairs.loc[pairs.method=="H2","allowed"].nunique()
    rows=[
      ["T-AFD-P3","等宽屏中心","S3-P3、β=0.10",fmt(v.incident,3)+" kW/m²",v.incident==1050],
      ["T-AFD-P0 至 P4","面积归一化","连续曲线按物理面积积分","五型均值 "+"/".join(fmt(x,0) for x in vals),np.allclose(vals,1000)],
      ["T-AFD-P0","两条线","S3-P0","工作 "+fmt(first.work)+"，复核 "+fmt(first.check),first.work==938 and first.check==950],
      ["T-dual","两点错位","S3-P1 下 860、上 1,000",f"下 {l.left.iloc[0]:+.3f}，上 {l.left.iloc[1]:+.3f} kW/m²",l.left.tolist()==[-5,45]],
      ["T-state","热修正","T=427.5 ℃、r=0.5",f"原始 {a['limit']:.3f}，复核 {a['check']:.3f}",np.allclose([a["limit"],a["check"]],[902.5,857.375])],
      ["B00","静态差值","同一镜表与日照",f"{s['delta']:.6f} MW，{s['relative']:.4f}%",abs(s["closure_mw"])<1.e-8],
      ["E1-B00-H2","高度数量","7 选 2，可只用一点",f"{two} 对",two==21],
      ["B00-static 等","跨屏分母","非空行按去向，非空列按来源",f"行、列和偏离 1 至多 {abs(row-1).max():.2e}、{abs(col-1).max():.2e}",np.allclose(row.dropna(),1) and np.allclose(col.dropna(),1)],
      ["B00-hold","原热点","384×96、300 s",f"缺 {h.shortfall_kw_m2:.6f} kW/m²，占 {h.share_needed:.3%}",abs(h.shortfall_kw_m2-379.65)<.01],
      ["T-integral","事件热量","300 MW 持续 15 s",f"{energy:.6f} MWh",energy==1.25]]
    if not all(r[-1] for r in rows):
        raise ValueError(str([r for r in rows if not r[-1]]))
    csv_out(OUT/"formula_checks.csv",pd.DataFrame(rows,columns=["experiment","item","condition","actual","ok"]).assign(notice=NOTE))
    return table(["试验编号","项目","条件","程序复算","判定"],[r[:-1]+[yn(r[-1])] for r in rows])


def evidence(summary):
    uid=data("validation/ui_cli_cells") if (OUT/"validation/ui_cli_cells.csv").exists() else None
    xml=OUT/"validation/junit.xml"
    tests="未运行或未找到自动测试记录"
    if xml.exists():
        x=ET.parse(xml)
        suites=list(x.iter("testsuite"))
        counts={k:sum(int(r.attrib.get(k,0)) for r in suites) for k in ("tests","errors","failures","skipped")}
        tests=f"选定的哈密与兼容入口测试共 {counts['tests']} 项，通过 {counts['tests']-counts['errors']-counts['failures']-counts['skipped']}，失败 {counts['failures']}，错误 {counts['errors']}，跳过 {counts['skipped']}"
    ordinary=summary[summary["mode"]=="static"].set_index("experiment")
    ev=data("event_summary").set_index("experiment")
    ext=data("recovery_summary").set_index("experiment")
    w=data("recovery_windows").set_index("series")
    e=data("static_compare").set_index(["experiment","method"])
    b=read(OUT/"baseline_summary.json")
    parts=b["split"]
    st=data("baseline_stages")
    raw=data("baseline")
    original=read(BASE/"case.json")
    meta=read(OUT/"cases"/"B00"/"environment.json") if (OUT/"cases"/"B00"/"environment.json").exists() else {}
    h1,h2,h7=[e.loc["E1-B00",k] for k in ["H1","H2","H7"]]
    den=h7.power_mw-h1.power_mw
    eta=fmt(100*(h2.power_mw-h1.power_mw)/den,2)+"%" if (
        all(x.feasible for x in (h1,h2,h7)) and den>max(h7.gap_mw,h1.gap_mw,1.e-9)) else "不适用"
    r3,r4=[ev.loc["E-S3-P0-"+k] for k in ["D3","D4"]]
    best=ext.loc[adjacent_tests("E-S5-P3-mask-pm0p001")[0]]
    range3=ordinary.loc[["B-S3-P"+str(j) for j in range(5)]].power_mw
    first=ordinary.loc["B-S1-P3"]
    last=ordinary.loc["B-S5-P3"]
    hold=raw[(raw.item=="hold")&(raw.unit=="%")].iloc[0]
    def img(i,title):
        return f"![图 {i}　{title}](figures/{FILES[i-1]}.png)"
    p=[]
    put=p.append
    put("# 哈密一期 APS 研究与验收记录　V3")
    put(f"""**{NOTE}。** ① B00 增加 {b['delta']:.3f} MW，主要来自多投 {parts['aps']['count']:,} 面镜，共同镜反而少吸收 {abs(parts['both']['delta_mw']):.3f} MW。② E1-B00 其余 15 区冻结，H2 对 H1 多吸收 {h2.delta_mw:.3f} MW，少撤 {int(h2.fewer_off)} 面，H7 再增 {h7.delta_mw:.3f} MW。③ B00-hold 仅撤 E1 无法消除 E2 热点。E-S3-P0-D3 在云散瞬间已越线，事后动作没有正时间预算。仅在 S5-P3、D1、采样前 1 ms 的一组阶跃试验中，已通过点从检测到光斑移开的最长用时为 {best.from_detection_s:.3f} s。④ 全场 P3 固定 B00 在 S1、S2 失效，重算从 {first.power_mw:.3f} 增至 {last.power_mw:.3f} MW。同均值 S3 五形状相差 {range3.max()-range3.min():.3f} MW，额外放宽至 1,800 和 2,100 两个样点均为 {ordinary.loc['X-wider-1800','power_mw']:.3f} MW。⑤ F-fixed 加盐温修正后受限屏由 W1 转至 E5，旧镜单失效。EF 四组在现有预测步距下无法区分所需提前量。以上为本机复算或模型试验，真实材料极限和动作能力待核。""")
    put("[组会八图 PDF](figures/Hami-APS-V3.pdf)　·　[场景与结果](afd_comparison.csv)　·　[解析配置](afd_scenarios.csv)　·　[复算说明](README.md)　·　[版本清单](manifest.json)")
    put("## 01　理论与工程输入")
    put("保留现有镜场、有限尺寸光斑和两路串联焓升。静态以给定时刻的全场吸收光功率为唯一目标，选出起始点及整镜清单。动态将云下起点、在途镜位和盐路储热作为状态，每周期搜索允许的点位与投撤组合，最后只比较相同事件窗口内全过程通过方案的吸收热量。均匀度、动作量及行程均不计入目标。")
    put("全场表面按圆柱弧长和高度积分。对每格 g，P截获 = 10⁻³ Σ A_g q_g，P吸收 = 10⁻³ Σ α_g A_g q_g，单位 MW。实际 q = 固定背景 q⁰ + Σ F_gik x_ik，F 已包含对应镜的 DNI × 云透过率。每镜至多选一个可见目标，不选即撤。吸收率 α=0.95 与保留 5% 复核裕度彼此独立。约束直接比较入射量，不给 AFD 重复乘吸收率。")
    put(f"**共用输入**　B00 / {b['signature']}，北京时间 {original['time']}，晴空 DNI {original['dni']:.0f} W/m²，太阳高度 {original['sun_el_deg']:.4f}°、方位 {original['sun_az_deg']:.4f}°。基线分支 {meta.get('branch','见 manifest')}，提交 {meta.get('sha','见 manifest')}，工作区已有未提交改动。原始状态、补丁、依赖、单线程环境、硬件和镜表摘要保存在 cases/B00。原型复算仅使用本机项目资料。会议文本按校订稿核对，目录未提供可独立复听的音频。会议与图纸逐项对照在仓库 docs/HAMI-SOURCES.md。")
    put("坐标表 14,564 条减 4 面移走、60 面待定，保留 14,500 面有 KKS 的候选，比说明书 14,366 多 134 面。含待定位置的图纸 14,560 与坐标表剔除移走项后相符。镜号保持原值，候选可用假设仍需现场清册复核。塔心按 00 环 79 点拟合，格网东 416501.5000 m、北 4831770.0001 m。本地标高零点暂用端板中位数 713.9787 m，转心按端板 +4.62 m。吸热器中心高 200 m，直径 14.15 m，受热区 192.155–207.845 m。")
    put(f"**E1 两种数量**　北向为 0°，顺时针正，按 E1…E8、W8…W1 各 22.5° 展开。格北得到 {b['coordinates']['grid_e1']:,} 面，近似真北得到 {b['coordinates']['true_e1']:,} 面。近似收敛角 {b['coordinates']['grid_north_deg']:.9f}°，全场 {b['coordinates']['different']} 面换区，E1 进 {b['coordinates']['entered']}、出 {b['coordinates']['left']}。主试验沿用原型真北近似。E1-GridN 只替换 E1 可调集合，保留其他镜原指向，H2−H1 为 {e.loc['E1-GridN','H2'].delta_mw:.6f} MW，少撤 {int(e.loc['E1-GridN','H2'].fewer_off)} 面。它是分区敏感性试验。见 [逐镜分区](sector_crosswalk.csv)。")
    put("**盐路**　A 路 E1 → E2 → E3 → E4 → W5 → W6 → W7 → W8。B 路 W1 → W2 → W3 → W4 → E5 → E6 → E7 → E8。A/B 为建模标签，按工程说明图 1 与任务指定路径建模。屏内上下流向、联箱和旁路待签发图。入口 290 ℃，两路末屏 W8、E8 各自取峰筛查 565 ℃，不采用混合出口平均值。见 [管屏连接](circuits.csv)。")
    put("## 02　B00 对照与逐镜归因")
    put("原型的候选排序曾使用含 CV 与两路温差的启发评分，B00 单独保留以追溯。新场景完全移除这两项，逐个候选硬约束复核并按实际吸收功率比较。S3-P0 两种排序在本工况选中同一镜单。原型入口依次为 scripts/adapt_hami.py、common.snapshot、sun.solar_position、hami.beams_at、hami_study.static_patterns、hami.optimize_load、FieldModel.operate、salt_temperatures / outlet_peaks、hami_study.solve、scripts/check_hami_flux.py 与 hami_dashboard.export。原点位库由居中加 9 个高差与南侧收缩组合各配 −2°、0°、2° 的正弦方位偏移组成，共 28 组全场联动姿态。高度交替上下错开，南侧收缩取 0 或 0.45。每区六个等镜数径向组共用该区一点，96 组可跨区投撤。两种基准都独立优化投撤。")
    put(table(["B00","阶段","镜数或等效面","截获 MW","吸收 MW","峰值 kW/m²","工作线","复核线"],[
       ["APS" if x.method=="aps" else "居中",{"all":"全投","continuous":"连续","round":"取整","repair":"修复","check":"细网复核"}[x.stage],
        fmt(x.count,3 if x.stage=="continuous" else 0),fmt(x.intercepted_mw,6),fmt(x.absorbed_mw,6),fmt(x.peak_kw,7),yn(x.work_pass),yn(x.check_pass)] for x in st.itertuples()]))
    put("前四阶段采用 192×48，末行以 384×96 重新积分。56.994 MW 比较的是两套修复后整镜在同一运行网格的吸收量。原连续 LP 对 938 有约 5×10⁻⁷ kW/m² 数值超出，按原始数值列为工作线未通过。全投项仅供诊断。稳态假设损失和储能变化均为零，模型净入盐等于表面吸收，实际热损和净入盐未测。")
    put(table(["KKS 集合","镜数","APS 均值 kW/面","居中均值 kW/面","吸收变化 MW"],[
       [label,fmt(parts.get(code,{}).get("count",0),0),fmt(parts.get(code,{}).get("aps_kw")),fmt(parts.get(code,{}).get("center_kw")),fmt(parts.get(code,{}).get("delta_mw",0),6)]
       for code,label in [("both","共同投入"),("aps","仅 APS"),("center","仅居中"),("off","均撤")]]))
    put(f"新增镜平均贡献 {parts['aps']['aps_kw']:.3f} kW/面，超过共同镜的 APS 均值 {parts['both']['aps_kw']:.3f} kW/面。居中独有集合为空，原居中投入镜全部保留。共同镜改点后截获减少，新增镜抵消这一损失。分解闭合残差 {b['closure_mw']:.3e} MW。基准不含镜间阴影、遮挡及指向随机偏移，不能据此推断实际遮挡变化。见 [逐镜功率](mirror_power_delta.csv)、[阶段](baseline_stages.csv)。")
    put("**原报告引用与本机复算**　下表只列原型 B00。各项的时刻、网格、镜单摘要、角度和标高见 [复算差异](baseline.csv)。")
    put(table(["项","单位","原报告","复算","差值","时刻 s","峰值屏"],[
      [x.item,x.unit,fmt(x.reference,3),fmt(x.computed,6),fmt(x.delta,6),fmt(x.outlet_time_s if pd.notna(x.outlet_time_s) else x.sec,3),x.outlet_panel if pd.notna(x.outlet_panel) else x.panel] for x in raw.itertuples()]))
    put("原型移动云影全程细网峰在 300 s，突发云散全程峰在 180 s。突发 300 s 的 93.859% 是刚清空时联合动作的值，同一细网、不同时间。原型四组合按照 285 s 和 300 s 的点与镜单交叉重放。前三种错配保持一个 15 s 周期，后续沿共同记录演化。联合项直接生效。温峰为五档库存下两路末端最大值，完整依据在 B00-original/response_audit.csv。")
    diagnostics=raw[(raw.sec==300)&raw.item.isin(["hold","aim_only","mask_only","aps"])].set_index("item")
    temp=raw[raw.unit=="℃"].set_index("item")
    put(table(["300 s 组合","q 峰","复核余量","峰温 ℃","温度余量 ℃","联合判定"],[
        [name,fmt(diagnostics.loc[k].peak_kw,6),fmt(diagnostics.loc[k].check_remaining,6),
         fmt(temp.loc[k+"_outlet"].computed,6),fmt(565-temp.loc[k+"_outlet"].computed,6),
         yn(diagnostics.loc[k].check_pass and temp.loc[k+"_outlet"].computed<=565)]
        for k,name in [("hold","旧点旧镜单"),("aim_only","只换点"),("mask_only","只换镜单"),("aps","同时更新")]]))
    put("只换镜单超出复核线 0.101661 kW/m²，虽未超过原始 AFD，仍不能采纳。联合动作温度余量约 0.054 ℃，缺少足以支持这一精度的现场数据。下面的 D0 至 D4 独立生成云下稳态，每种策略单独推进。")
    put("## 03　AFD 选择、逐格复核与静态扫描")
    put("默认原型 S3-P0，另外五个一键项均为 P3。先选预设和作用屏，可叠加五档、查看物理高度、切换模型和批量计算。自定义 CSV 必须有 panel、u、value、type、unit，零值还要 forbidden=true。absolute 用 kW/m2 逐屏保留绝对值，shape 用 1 并按面积归一，屏内分段线性插值，禁止越界和跨缝外推。无热初态时只预览空间曲线，另可输入示例温度与分路流量查看降额。核准来源缺表时拒绝计算。")
    put("令 ξ=2(z−192.155)/15.69−1。P0 为 1，P1/P2 为 1±βξ，P3/P4 为 1±β(1−3ξ²)/2。β 默认 0.10。各形状乘 L₀ 后按固定物理面积归一，等宽屏因子为 1。q 与 L 均在同一单元中心取点值。对全部 25 组合和三级网格逐格核对，网格中心算术均值相对连续均值的最大绝对差为 "+fmt(data("limits_verified").sampling_error.abs().max(),6)+" kW/m²，不用各自网格均值改写曲线。")
    put("逐格独立得到 C工作=(1−m−δ)L、C复核=(1−m)L，m=0.05、δ=0.012。分别找最大 q、q/L、q/C复核 和最小 C复核−q，同时记录工作线利用率及余量。检查用未舍入 q>C，等于边界通过。L=0 时用 q>0 判禁照，不作除法。S5-P0 给出 1,219.4 和 1,235，原全投 1,226.744 位于两线之间。")
    put(table(["u","P0","P1","P2","P3","P4"],[[pct(i,0),*[fmt(y,1) for y in v]] for i,v in
           data("profile_five_points").pivot(index="u",columns="scenario",values="incident").iterrows()]))
    put(img(1,"五档限制程度与原型常数线"))
    put(img(2,"同均值形状对照"))
    put("**A 与 B**　基准镜单、太阳和盐流不变时，A 的第一处受限位置在 W1，方位 348.516°、标高 203.391 m。B 在各档重新搜索同一 28 组。A 的数值只表示旧镜单受到的限制。")
    def ab():
        for i in range(1,6):
            old=ordinary.loc[f"A-S{i}-P3"]
            new=ordinary.loc[f"B-S{i}-P3"]
            with np.load(OUT/"static"/new.name/"static.npz") as z:
                height=z["pose"][0,1]
            yield [f"S{i}-P3",yn(old.feasible),fmt(old.min_left),fmt(new.power_mw,6),
                   fmt(new.online,0),fmt(new.off,0),fmt(height,4),new.hot_panel,pct(new.max_check,3),
                   fmt(new.peak_a_c),fmt(new.peak_b_c)]
    put(table(["A/B","A 旧单","A 余量","B 吸收 MW","B 投入","B 撤镜","E1 高 m","最紧屏","复核率","A 路 ℃","B 路 ℃"],ab()))
    put(f"同样的日照从 [S3-P0](static/B-S3-P0/replay.html) 切到 [S1-P3](static/B-S1-P3/replay.html)，屏中原始值从 1,000 变为 735，屏底/顶为 630。镜数从 13,639 降至 {int(first.online):,}，两次均通过三级复核。原镜单直接套严档失败。进一步试探 X-wider-1450 时全部投入，功率 353.586 MW。1,800 与 2,100 两项均选 14,406 面，A/B 峰温 564.989 和 564.999 ℃。在当前候选和双路预算下出现平台，只能限定到已算点。")
    put(img(3,"P3 五档的冻结与重新优化"))
    pivot=ordinary[ordinary.index.str.fullmatch(r"B-S\d-P\d")].pivot(index="severity",columns="profile",values="power_mw")
    put("**C 同均值形状**　表内为 25 组全场独立重算的吸收功率，单位 MW。每列随档位放宽均未下降。同一行不按严苛程度排序。")
    put(table(["档位",*pivot.columns],[[i,*[fmt(v) for v in row]] for i,row in pivot.iterrows()]))
    put("B-S3-P3 运行网格入射峰在 E5，复核率最高在 W1。审计网格入射峰在 W5，复核率最高在 E2。P3 给予中部更多容量，P4 收紧中部。本工况二者差异来自空间分配与整镜选取。各档适用范围、背景曲线和状态修正在 [配置索引](afd_scenarios.csv)，对应逐屏曲线在 [曲线样本](afd_profiles.csv)。")
    put(img(6,"展开面上的入射、限值、复核利用率与余量"))
    put("## 04　E1 固定背景与多点收益")
    put("D 组冻结其余 15 区的姿态和镜单，仅 E1 调点和投撤，整圈始终复核。方位 11.640181°，绝对标高为 194、196.515132、198、200、202、204、206 m。可见性按正面入射、正贡献及可用状态筛选，未取得机械可达性实测。背景先算 q⁰ 并扣减两路剩余容量。超出复核线立即记录指定背景失败。每镜 Σₖ xᵢₖ≤aᵢ，选点 xᵢₖ≤yₖ，Σ yₖ≤B。各格 Σ Fᵢₖxᵢₖ≤C工作−q⁰，最终实际镜单按三级复核线与两路出口检查。")
    put("G 逐点采用六组比例与固定优先顺序，H1 逐点单镜选取，H2 枚举 21 对并允许仅用一个点，H7 可用全部七点。H1 最佳可行解进入相应 H2 对，H2 最佳解进入 H7。每子问题预算 18 s、至多 35 轮，使用 HiGHS 对偶单纯形 LP、违反约束补入、整镜取整和修复。原始/对偶容差 10⁻⁹。以非负对偶价格计算松弛上界。G 不充当逐镜上界。结果是已取得的可行值，未证明全部整数方案的全局最优性。")
    same=data("same_height")
    put(table(["E1-B00 高度 m","G MW","H1 MW","差 MW","相对","少撤面数"],[
           [fmt(x.z_m,6),fmt(x.G,6),fmt(x.H1,6),fmt(x.delta_mw,6),fmt(x.delta_percent,4)+"%",x.fewer_off]
           for x in same.query("experiment=='E1-B00'").itertuples()]))
    put(table(["方法","全场 MW","E1 投 / 撤","A / B ℃","用点数","较前项 MW","相对","上界 MW","差距 MW","求解 s","停止"],[
        [m,fmt(x.power_mw,6),f"{x.e1_on:.0f} / {x.e1_off:.0f}",f"{x.peak_a_c:.3f} / {x.peak_b_c:.3f}",
         int(x.height_count),fmt(x.delta_mw,6),pct(x.delta_percent/100,4),fmt(x.upper_mw,6),fmt(x.gap_mw,6),
         fmt(x.elapsed_s),x.stop] for m,x in e.loc["E1-B00"].iterrows()]))
    put(f"H1 用 196.515132 m。H2 将 1,171 面分配到这一高度，92 面分到 206 m。H7 实际用六个高度，依次为 194 至 204 m 的 105、1,095、40、40、2、4 面。以取得的 H1、H7 差值作分母，第二点实现了 {eta} 的增益。H2 对 H1、H7 对 H2 均超过各自报告的松弛差距。求解时间按子问题累加，共享光学响应和重算整批另计，E1-B00 整批约 {h7.total_s:.2f} s。")
    put(table(["背景编号","G MW","H1 MW","H2 MW","H7 MW","H2−H1 MW","少撤","状态"],[
         [eid,*[fmt(g.loc[m,"power_mw"]) for m in ["G","H1","H2","H7"]],fmt(g.loc["H2","delta_mw"]),fmt(g.loc["H2","fewer_off"],0),
          "背景越线" if not g.loc["H2","feasible"] else "仅光学诊断" if g.loc["H2","optical_only"] else "通过"]
         for eid,g in e.groupby(level=0) for g in [g.droplevel(0)]]))
    put("S1、S2 全场严档的原背景自身超限，单独改变 E1 无法补偿。expanded 先重算背景再锁定，不能把背景重算计作多点收益。only 只改 E1 限值，背景沿用 S3-P0。am、pm 为北京时间 11:42、15:42，lowDNI 为 700 W/m²。dark 其余全撤，adj 仅留 W1 和 E2。低负荷仅作光学诊断。E1-S5-P3 的 H2 在投入数相同时仍有功率收益，说明点位可以改变截获。")
    put(f"{len(same)} 对同高度方案在三级网格各自核对，见 [同点对照](same_height.csv)、[逐网结果](height_grids.csv)。六镜三点合成小样本 T-MIP-1 至 3 的 MILP 与穷举最大差 {data('small_mip').residual.abs().max():.3g}。E1 运行目录逐项保存候选、可见性、逐镜高度、试算和背景。")
    repair=data("repair_summary")
    put("**整镜修复**　逐次按面积加权总超额 V=Σ A[q−C]₊ 的减少量除以损失吸收 kW 排序，分母非正不参与评分。每次更新全部相关网格与支路预算，再测试换镜和回填。以复核线为修复目标的 V_check 和 refill_check 各七个高度在加密后全部失败。按工作线的 V_work 和 refill_work 各七项均通过。原 18 轮上限只代表方法耗尽预算。")
    put(table(["196.515132 m","E1 投入","运行网 MW","峰值 kW/m²","工作线","三级复核"],[
        [x.method,x.online,fmt(x.power_mw,6),fmt(x.q),yn(x.work_pass),yn(x.all_grids_pass)] for x in repair[repair.k==1].itertuples()]))
    put("回填试验以全投后削减为起点，和 H1 的 LP 取整路径不同，k1 工作线回填略高于 H1。保留该反例，主表 H1、H2、H7 使用同一求解方法。见 [修复明细](repair_grids.csv)。")
    put(img(4,"相同背景下的 G、H1、H2、H7 对照"))
    dynamic(p,ev,ext,w,hold,img)
    thermal(p,ordinary,ev,ext,img)
    validation(p,tests,uid,summary)
    return "\n\n".join(p)+"\n"


def dynamic(p,ev,ext,w,hold,img):
    put=p.append
    put("## 05　热点从哪里来，哪些扇区能解除")
    hs=data("hotspot_sources").query("experiment=='B00-hold' and grid=='384×96' and metric=='q'").nlargest(5,"share")
    cap=data("control_capacity")
    c=cap[(cap.experiment=="B00-hold")&(cap.grid=="768×192")]
    src=data("power_matrix").query("experiment=='B00-static' and source=='E1'").set_index("panel")
    put(f"B00-static 按 16×16 截获功率矩阵计算，E1 发出的有效截获功率有 {src.loc['E1'].destination:.3%} 落在 E1，E1 屏收到的截获功率有 {src.loc['E1'].origin:.3%} 来自 E1 扇区。E1 还给 W1 贡献 {src.loc['W1'].intercept_kw/1000:.6f} MW 截获功率，这一部分进入 B 路。去向按行，来源按列，分母为零时空置。局部峰值份额须逐镜重算。")
    put(f"原型 B00-hold 300 s，384×96 网格 E2 的方位 {hold.az_deg:.5f}°、标高 {hold.z_m:.6f} m 处入射 {hold.peak_kw:.6f} kW/m²。按复核线至少削减 {abs(hold.check_remaining):.6f} kW/m²，占该点 {abs(hold.check_remaining)/hold.peak_kw:.3%}。比例只适用于这一格。")
    put(table(["扇区","该点可释放 kW/m²","占该格","区内首镜 KKS","首镜 kW/m²"],[
        [x.sector,fmt(x.release_kw_m2,6),pct(x.share,3),x.kks,fmt(x.kks_kw_m2,6)] for x in hs.itertuples()]))
    put(table(["理想撤尽范围","可撤面数","剩余背景最紧屏","最小余量 kW/m²","三级审计中的 768×192"],[
        [str(x.dispatch).replace("|","、") if pd.notna(x.dispatch) and x.scope!="all" else "全场" if x.scope=="all" else "保持",
         x.removable,x.panel,fmt(x.remaining_kw_m2),"排除" if x.excluded else "未排除"] for x in c.itertuples() if x.scope!="greedy-0"]))
    put("在光斑非负、限值冻结、固定镜贡献不变的假设下，E1 全撤仍有负余量。加入 W1 与 E2 后限制转至 E3。按剩余热点逐次加入 E2、E3、E4，光学下界才通过。该贪心序列未证明调度范围最小。下界非负还要验证动作顺序、热状态和泵响应。见 [来源](hotspot_sources.csv)、[乐观下界](control_capacity.csv)、[跨屏功率](power_matrix.csv)。")
    put(img(5,"扇区功率矩阵与旧热点局部贡献"))
    put("**换成新初态后再次检验**　每档先固定当天静态姿态，再从 E2 遮云下的共同镜单和热工稳态开始。E- 案例在事件前已运行 60 s。以下按 D3 在 0⁺ 实际执行状态的冻结限值计算最坏余量。轴线指向可调集与允许投撤集独立。")
    executed=data("control_capacity_executed")
    caprows=[]
    for eid,g in executed.groupby("experiment"):
        z=g.groupby("scope").remaining_kw_m2.min()
        caprows.append([eid,*[fmt(z.loc[n]) for n in ["none","E1","E1+W1+E2","all"]]])
    put(table(["试验","保持","仅 E1 全撤","E1+W1+E2 全撤","全部撤出"],caprows))
    put("E-…-aimE1-… 实际调度组将云影固定在 E2，点位只许 E1 改，投撤另设权限。S1-P3、S3-P0、S3-P3 下，仅 E1、邻区及贪心范围的受测策略均未通过。全场投撤的瞬时参照及 40% 预留通过。S5-P3 的邻区瞬时及提前预留也通过。全场撤镜有效不能视为 E1 单区成功。逐区动作量见 [动作分区](actions_by_sector.csv)，48 次试验见 [权限回放](permission_replay.csv)。")
    put("## 06　独立动态策略与响应时间")
    put("合成云团取旧突发案例 285 s 空间透过率，半径 450 m，中心透过率 0.10，边缘过渡 70 m。冻结晴空 800 W/m² 和太阳方向。0 s 恢复，采用阶跃或 45 s 线性斜坡。时钟每 15 s 采样，移动采样相位，物理窗口固定在 −60 至 +240 s。云下流量按负荷另留 2.5% 请求，限制在额定的 25%–100%，泵速暂用 0.8 kg/s²。运行组仅使用已到达的测量和已知晴空包络。lead 组使用未来真值，单列为理想预知。")
    put("控制库由云下、晴空、不同分路负荷预算及分层撤镜的整镜清单去重后，组合目标扇区的五种姿态。相对静态点，方位/高度依次取 (0,0)、(+0.5°,−0.5 m)、(−0.5°,+0.5 m)、(0,−0.5 m)、(0,+0.5 m)。相邻指令每轴最多变 0.5。每周期穷举当前允许的组合，按当前吸收功率降序，同一起点复制五档库存，检查支路功率、瞬态预算和三级网格。未找到候选、超时或在途时保持实际状态并继续积分。动态优化限于控制库，未证明全时域最优。")
    put("D0 全保持，D1 仅重选投撤，D2 仅调点，D3 联合，D4 提前预留。D4 对测得的恢复度 x 使用 x+ρ(1−x) 做晴空恢复约束检查，功率仍按当时观测计。ρ 表示恢复增量的比例，不改原始限值或 5% 裕度。云前动作和功率已进入整窗积分。")
    selected=ev[(ev.category=="policy")&ev.static_source.str.startswith("B-")]
    put(table(["试验","q 峰","越复核 s","越 AFD s","A / B 峰温 ℃","动作次数","吸收 MWh","判定"],[
        [eid,fmt(x.peak_kw),fmt(x.over_s),fmt(x.raw_over_s),fmt(x.peak_a_c)+" / "+fmt(x.peak_b_c),
         fmt(x.actions,0),fmt(x.energy_mwh,6),yn(x.passed)] for eid,x in selected.iterrows()]))
    put("上述策略按检测前 1 ms 云散、额外执行延迟 1 s、D4 预留 40% 运行。失败项的吸收量仅供诊断。S5-P3 中 D1 与 D4 的共同窗口均通过，D1 多收 "+fmt(ev.loc["E-S5-P3-D1"].energy_mwh-ev.loc["E-S5-P3-D4"].energy_mwh,6)+" MWh。该差值只适用于表中相位与执行模型。D3 在云下已经变动目标，晴空恢复时与固定点 D1 的实际姿态不同，因而可能先越复核线。")
    put("[D3 联合调度回放](replays/E-S3-P0-D3/replay.html)　·　[D4 提前预留](replays/E-S3-P0-D4/replay.html)　·　[温流联合](replays/EF-combined-D4/replay.html)")
    d=ev.loc["E-S3-P0-D3"]
    c=data("events/E-S3-P0/E-S3-P0-D3/decisions")
    first=c[c.observed>0].iloc[0]
    a=data("events/E-S3-P0/E-S3-P0-D3/batches")
    sent=a[a.after_cloud].iloc[0]
    put(f"**最早失败样本 E-S3-P0-D3**　0⁺ 即在 {d.q_panel} 超限，{d.q_grid} 峰值 {d.peak_kw:.6f} kW/m²。全场越线并集 {d.over_s:.6f} s，最长单格 {d.worst_cell_s:.6f} s。{first.sample_s:.6f} s 检测，{first.arrived_s:.6f} s 到数并开始求解，{first.solve_end_s:.6f} s 求解结束，{first.verify_end_s:.6f} s 复核后发出，{sent.delivered_s:.6f} s 送达起转，{sent.leave_s:.6f} s 端点切换，{sent.ack_s:.6f} s 回执。泵请求在 {d.pump_start_s:.6f} s 开始响应。从检测到生效 {d.from_detection_s:.6f} s。")
    put(f"同相位 E-S3-P0-r0-pm0p001-d0 的额外执行延迟为零，仍有 {ev.loc['E-S3-P0-r0-pm0p001-d0'].over_s:.6f} s 光学越线。全链条瞬时 E-S3-P0-ideal 通过。云前已采取预留的 E-S3-P0-D4 最低余量 {ev.loc['E-S3-P0-D4'].min_left:.3f} kW/m²。接收到回执和光斑真正离开是两个不同的时间。")
    put(img(7,"云散、测量、指令、流量与温度"))
    put("**延长窗口复核**　R- 编号沿用原控制时钟、库存、在途队列和实际镜单，再运行到 +720 s。稳定性另要求最后一分钟五档双路末温变化不超过 0.01 ℃，持续超温仍标截断。原 300 s 与延长 780 s 的累计热量分别保存。")
    old=ext[ext.parent.notna()]
    put(f"原 {len(ev):,} 条中 {int(ev.passed.sum()):,} 条通过原窗口筛查。原时钟复现后，前缀热量最大差 {old.prefix_error_mwh.abs().max():.3e} MWh，峰温最大差 {old.prefix_error_c.abs().max():.3e} ℃。原先仅因截断未通过的 {len(old[old.original_reason=='truncated'])} 条全部在后续稳定并通过。延长后原事件中仍有 {len(old[~old.passed]):,} 条未通过。另对 S5-P3 斜坡临界区间加密 {len(ext)-len(old)} 点。延长后仍有 {int(ext.truncated.sum())} 条处于截断状态，另列失败，未作恢复时间推断。全部 {len(ext):,} 条延长记录中有 {int(ext.passed.sum())} 条通过。各组包括故障注入、不同初态和步长重复，比例不代表成功概率。")
    tail=ext[ext.truncated]
    if len(tail):
        persistent=tail[(tail.last_hot_s==tail.end_s)&tail.settled]
        both=tail[(tail.over_s>0)&(tail.over_temp_s>0)]
        put(f"核对 [延长试验末态](recovery_summary.csv) 后，{len(persistent)} 条在最后一分钟两路温度变化已小于等于 0.01 ℃，到结束时仍有出口超温。{len(both)} 条同时有光学越线和出口超温记录，这些工况即使后续恢复也已违反全过程约束。")
    put("**本机计算时钟下的离散边界**　同一场景、策略、相位只报已算点。表中第一列的 pm0p001 表示采样前 1 ms，p0p001 表示采样后 1 ms。其余依次为上次采样后 5、10、14.9 s。mask 为 D1 阶跃，r0 / r45 为 D3 阶跃 / 45 s 恢复。")
    put(table(["R- 对应序列","已通过的额外延迟 s","最长样点 s","相邻失败 s"],[
        [name,x.passed_delays_s if pd.notna(x.passed_delays_s) else "无通过点",fmt(x.max_tested_pass_s,5),fmt(x.above_fail_s,5)]
        for name,x in w[(w.scenario=="S5-P3")&w.strategy.isin(["D1","D3"])].iterrows()]))
    good,bad=(ext.loc[name] for name in adjacent_tests("E-S5-P3-mask-pm0p001"))
    missed=ev.loc["E-S5-P3-mask-p0p001-d0"]
    put(f"**D1 阶跃**　[{good.name}](replays_extended/{good.name}/replay.html) 的额外延迟 {good.delay:g} s，云散至首批生效 {good.first_effective_s:.6f} s，测到至生效 {good.from_detection_s:.6f} s。相邻 [附加 {bad.delay:g} s](replays_extended/{bad.name}/replay.html) 没有光学越线，1,500 kg 档 A 路在 {bad.peak_a_s:.3f} s 达到 {bad.peak_a_c:.6f} ℃，超温 {bad.over_temp_s:.3f} s。采样后 1 ms 即使附加延迟为零，{missed.first_hot_s:.3f} s 超温早于 {missed.first_detect_s:.3f} s 检测，0–15 s 的受测点均未通过。这里的 {good.delay:g} s 只适用于该模型、初态和相位。")
    adjacent=ext[ext.series=="E-S5-P3-r45-p0p001"].sort_values("delay")
    yes=adjacent[adjacent.passed].iloc[-1]
    no=adjacent[adjacent.delay>yes.delay].iloc[0]
    put(f"**D3 斜坡**　云散在采样后 1 ms 开始。4 s 时原 240 s 截止点仍在升温，继续到 720 s 后通过。加密后 [{yes.name}](replays_extended/{yes.name}/replay.html) 的附加延迟 {yes.delay:g} s、从检测到生效 {yes.from_detection_s:.6f} s、A 路峰值 {yes.peak_a_c:.6f} ℃。相邻 [{no.delay:g} s](replays_extended/{no.name}/replay.html) 时 A 路 {no.peak_a_c:.6f} ℃，均无光学超限。边界温差小，未计入测温误差。")
    res=ext[(ext.category=="reserve")&(ext.phase==.001)&(ext.delay==3)&ext.passed]
    put(table(["阶跃、采样后 1 ms、额外 3 s","D4 已通过的预留比例"],[
        [label,"、".join(f"{x:.0%}" for x in sorted(group.reserve))] for label,group in res.groupby("static_source")]))
    fifteen=ext[(ext.category=="reserve")&(ext.phase==.001)&(ext.delay==1)&(ext.reserve==.15)&(ext.static_source=="B-S5-P3")].iloc[0]
    put(f"S5-P3、相位 +0.001、额外延迟 1 s 时，10% 和 20% 预留通过，15% 预留的 A 路峰温为 {fifteen.peak_a_c:.4f} ℃，{yn(fifteen.passed)}。D4 改变云下镜单与随后储热，可行性随离散决策变化。不能把第一处通过解读成其后所有值均通过。完整扫描含非连续通过段和相邻失败点，见 [原窗口](delay_windows.csv)、[延长窗口](recovery_windows.csv)。")
    put(img(8,"预留比例与执行延迟的通过范围"))
    put("**分批与故障**　延迟加在指令送达起转到端点切换之间。默认传感器 0.1 s、通信 0.1 s、回执 0.15 s。求解与整镜复核采用本机实测，泵与镜面可并行。在途保持旧光斑，按 KKS 顺序切换，尚无扫掠路径校核。以下故障在采样后 1 ms 云散。")
    put(table(["E-S3-P0","越复核 s","首批 s","末批 s","峰温 A ℃","执行记录"],[
        [k,fmt(x.over_s),fmt(x.first_effective_s),fmt(x.last_batch_s),fmt(x.peak_a_c),msg]
        for k,msg in [("batches","每批 800 面，间隔 0.5 s"),("refused","首次拒动 "+str(int(ev.loc["E-S3-P0-refused"].refused))+" 面"),
            ("ack","实际已切换但缺回执"),("inflight","20 s 延迟，在途保持 "+str(int(ev.loc["E-S3-P0-inflight"].busy_cycles))+" 周期"),
            ("timeout",str(int(ev.loc["E-S3-P0-timeout"].timeouts))+" 次超时")]
        for x in [ev.loc["E-S3-P0-"+k]]]))
    batches=ev.loc["E-S3-P0-batches"]
    stamp=data("events/E-S3-P0/E-S3-P0-batches/timeline")
    periods=stamp[stamp.check_over.ne(stamp.check_over.shift()) & (stamp.time_s>=0)]
    first_back=periods.loc[~periods.check_over,"time_s"].iloc[0]
    put(f"分批首批在 {batches.first_effective_s:.4f} s 生效，最坏剩余背景仍为负。{first_back:.4f} s 首次恢复至复核线内，{batches.last_batch_s:.4f} s 该命令最后一批完成。全窗共出现 {int(periods.check_over.sum())} 段光学越线，最后一段结束于 {batches.optical_recovery_s:.4f} s。见 [分批可达下界](reachable_capacity.csv)。执行数含重复动作，回执缺失独立标记失败。每次在途换令保留旧批次，下一周期按已执行实况重算。各失败项保留热轨迹。")
    batch_data=data("reachable_capacity")
    if "original_after_kw_m2" in batch_data:
        if (batch_data.groupby("experiment").initial_pose.nunique()!=1).any():
            raise ValueError("同一命令的初始姿态标识不一致")
        samples=batch_data[(batch_data.experiment=="E-S3-P0-batches")&(batch_data.grid=="(768, 192)")]
        if len(samples):
            spot=samples.iloc[0]
            put(f"**跟踪同一物理位置**　E-S3-P0-batches 云散后审计网格上，{spot.original_panel} 第 {spot.original_cell} 格的入射为 {spot.original_q_kw_m2:,.3f} kW/m²。下表保留每批生效后这一格的实际通量。审计网格全撤下界将已能动作的镜贡献置零，全场实际余量则按执行后的镜位取三级网格的最小值。批次从 1 编号，CSV 中 batch 从 0 编号。")
            put(table(["批次","生效 s","累计可动面","原格实际入射","本批削减","原格余量","全撤下界余量","全场实际余量"],[
              [int(r.batch)+1,fmt(r.time_s,4),fmt(r.reached,0),fmt(r.original_after_kw_m2),
               fmt(r.batch_relief_kw_m2),fmt(r.original_left_kw_m2),fmt(r.remaining_kw_m2),
               fmt(r.all_grids_left_kw_m2)] for _,r in samples.iterrows()]))
    put("**泵与低温**　下表三项为同一不利相位、D3、额外延迟 1 s。总过盐量为两路实际流量的时间积分。缺乏压降、泵效率和最低可用热盐温度，无法将过盐量换成电耗或合格供热量。固定入射 AFD 下升流量不直接降低光学入射。")
    put(table(["E-S3-P0","峰值 kW/m²","A 路峰温 ℃","最低出口 ℃","总过盐 kg","判定"],[
        [k,fmt(x.peak_kw),fmt(x.peak_a_c),fmt(x.min_outlet_c),fmt(x.total_flow_kg,1),yn(x.passed)]
        for k in ["r0-p0p001-d1","pump-high-0p001","pump-slow-0p001"] for x in [ev.loc["E-S3-P0-"+k]]]))


def thermal(p,ordinary,ev,ext,img):
    put=p.append
    put("## 07　热状态修正、负荷与误差")
    put("F 组采用 S3-P3、相同修正前形状、每路 396.924 kg/s 即额定的 93%，共同初始迭代种子为 290 ℃。以屏进出口平均温度作代理，θ=(T−290)/275，r=ṁ/426.8。按开关乘 1−aθ 与 1−b(1−r)，a=b=0.10，限定 0≤θ≤1、0.25≤r≤1。只对目标屏降额，超出域禁止外推。修正后不再归一。以下为假设的敏感性结果。")
    labels={"off_fixed":"固定","temperature":"仅温度","flow":"仅流量","combined":"联合"}
    put(table(["F 模式","旧单受限屏","旧单最低余量","旧单状态","重算 MW","投入面数","重算受限屏","A / B ℃"],[
        [text,x.hot_panel,fmt(x.min_left),yn(x.feasible),fmt(y.power_mw,6),fmt(y.online,0),y.hot_panel,
           fmt(y.peak_a_c)+" / "+fmt(y.peak_b_c)] for mode,text in labels.items()
        for x,y in [(ordinary.loc["F-fixed-"+mode],ordinary.loc["F-"+mode])]]))
    put("静态冻结本轮限值求解，按真实整镜回算两路，采用不增的限值包络迭代。温差容差 0.005 ℃、限值差 0.005 kW/m²、最多 12 轮。相同整镜连续稳定时再按最新物理限值核对，并单列与包络差值。动态每个候选复制同一周期起点，先检查当前状态，再预测 15 s 并取逐屏较严值；主时间轴只推进实际动作。五个库存共用一套动作，按各库存自身进出口计算逐屏修正，采用最严格的有效乘数。")
    lead=ext[(ext.category=="lead")&ext.parent.str.startswith("EF-",na=False)&ext.passed]
    put(table(["EF 模式","首次通过预知量，采样前 / 后 1 ms","D4 吸收 MWh","D4 最低余量 kW/m²"],[
        [text," / ".join(fmt(lead[(lead.modifier==mode)&(lead.phase==phase)].lead.min(),0) for phase in [-.001,.001])+" s",
         fmt(ev.loc["EF-"+mode+"-D4"].energy_mwh,5),fmt(ev.loc["EF-"+mode+"-D4"].min_left)]
        for mode,text in labels.items()]))
    put("EF 每组按本场景重建起点，预知扫描取 1、5、10、15、20、30、45 s，额外执行延迟 3 s。不同初态且按 15 s 采样，无法分辨更细的阈值变化。预知动作按决策输入先于观测变化的周期识别，普通云下调点另列。EF-combined-D0 的无效区间约 "+fmt(ev.loc["EF-combined-D0"].invalid_s)+" s。域外格的限值和比值留空，仍记录 q、温度和其他有效格的越线，未把无效约束当作通过。")
    put("**热工平衡**　同一路各屏流量相同，A+B 为总流量。ṁ(h出−h入)=P吸收−P损失−dU/dt，上屏出口传给下屏入口。研究模型按额定点定比热，采用八个串联完全混合盐库存。M 为每一屏的盐质量，不额外计金属热容。额定单屏 M/ṁ 约 3.51–5.86 s，八屏总尺度约 28–47 s。原型与 V3 复算均未引入可验证的热损和管壁动态。")
    put(table(["T-rated","原负荷 MW","总流量 kg/s","焓升 kJ/kg","等效比热 kJ/(kg·K)","用额定比热推算 MW"],[
        [str(x.percent)+"%",x.reported_load_mw,x.reported_flow_kg_s,fmt(x.enthalpy_kj_kg,5),fmt(x.implied_cp_kj_kg_k,6),fmt(x.predicted_mw)]
        for x in data("rated_heat").itertuples()]))
    balances=data("event_heat_balance")
    legacy=data("B00-original/thermal_audit")
    put(f"80% 行与额定比热下的预测相差约 15.03 MW，保留源表原值，需确认热负荷边界、进出口温度、散热和流量口径。静态 80 屏次最大焓流残差 {data('static_heat_balance').residual_kw.abs().max():.3e} kW。五案各五库存、双路共 {len(balances)} 屏次，DOP853 在相同分段中点输入下与解析状态最大差 {balances.max_numerical_c.abs().max():.3e} ℃，累计能量残差至多 {balances.residual_kj.abs().max():.3e} kJ。逐屏峰时绝对差最大 {balances.peak_shift_s.abs().max():.3f} s，平顶并列峰在浮点舍入下可选中不同时间。该核对仅验证数值积分。")
    put(f"旧脚本 peak_change_c 比较各库存与原 2,000 kg 档。2,500 kg 档最大差 {legacy[legacy.inventory_kg==2500].peak_change_c.max():.6f} ℃ 是库存敏感性。同为 2,000 kg 时差至多 {legacy[legacy.inventory_kg==2000].peak_change_c.max():.3e} ℃。没有实测温峰或测点时滞对照。")
    g=data("time_convergence").groupby("series")
    swing=lambda k:(g[k].max()-g[k].min()).abs().max()
    put(f"**时步加密**　{len(g)} 组各按 0.5、0.25、0.125 s 重算，固定同一测量、求解、执行时钟。每组判定变化数 {int((g.passed.nunique()>1).sum())}，A/B 峰温最大极差 {swing('peak_a_c'):.6f}/{swing('peak_b_c'):.6f} ℃，峰时 {swing('peak_a_s'):.3f}/{swing('peak_b_s'):.3f} s，复核线越线时长差 {swing('over_s'):.2e} s，超温时长差 {swing('over_temp_s'):.6f} s，累计热量差 {swing('energy_mwh'):.2e} MWh。对重复时间戳保留跳变前后值，按实际 dt 做梯形积分。单格越线用线性插值求交，全场取各格时间区间并集。")
    put("**光学复核**　运行、复核、审计网格分别为周向×高度 192×48、384×96、768×192。B00-static 与独立逐镜高斯截获积分的比较如下。三级网格积分差不能替代实测闭合。")
    put(table(["网格","入射峰","屏","截获 MW","独立积分 MW","差 kW","复核率"],[
        [x.grid,fmt(x.q,6),x.q_panel,fmt(x.intercepted_mw,6),fmt(x.independent_mw,6),fmt(x.difference_kw,6),pct(x.check_ratio,4)] for x in data("optical_closure").query("experiment=='B00-static'").itertuples()]))
    put("关键处另以审计格距的 1/8 采样，核查 16 条接缝两侧与上下端面。B00-hold 局部峰值 1,329.655 kW/m²，B-S3-P3 的 E2 热点细查最低余量约 11.398 kW/m²。审计网格约 57.9×81.7 mm，仍不能分辨单管周向温度和热应力。见 [局部采样](local_peaks.csv)。")
    motion=data("moving_perturbations").set_index("experiment")
    put(table(["移动 300 s","单项假设","原单审计峰","原单","重选 MW","撤 / 补","重选审计峰","重选"],[
        [idx,z.assumption,fmt(z.peak_audit),yn(z.feasible),fmt(v.power_mw),f"{v.removed} / {v.added}",fmt(v.peak_audit),yn(v.feasible)]
        for idx in [f"M0{k}" for k in range(8)] for z,v in [(motion.loc[idx+"-fixed"],motion.loc[idx+"-reselect"])]]))
    put("M01 的 384×96 峰值由 940.689820 乘 1.01 成为 950.096718 kW/m²。审计峰 950.720388，固定旧单失败。原点位重新投撤后撤 37 补 1，吸收 314.307257 MW，较该超限诊断值少 1.070166 MW。M04 为单独指向扰动，基线中心射线仍理想命中。M07 仅改变该帧泵速，未改变本帧结果，全事件慢泵见第 06 节。所有扰动均为研究假设。")


def validation(p, tests, uid, summary):
    put=p.append
    put("## 08　验收证据与公式复核")
    put(checks())
    put(tests+"。以下通过指软件测试或模拟条件下的筛查。未取得逐管测点、材料许用关系和真实动作记录，现场验证未运行。")
    counts=summary.groupby("mode").size()
    put(table(["试验类型","条目","表内口径"],[
        [title,fmt(counts.get(k),0),detail] for k,title,detail in [
            ("static","全场静态","固定旧单与独立重算分列"),
            ("static_E1","冻结背景","各背景 × G、H1、H2、H7，保留背景本身越线的条目"),
            ("dynamic","原事件","−60 至 +240 s，含故障与步长对照"),
            ("dynamic_extended","延长事件","−60 至 +720 s，含临界加密点，不能和原窗口热量混比")
        ]]))
    put(f"[场景索引](afd_scenarios.csv) 与 [计算索引](afd_comparison.csv) 以 experiment 一一对应，共 {len(summary):,} 条。B00、M00–M07、修复试验、验算和界面批次另存。没有将固定方案的失败诊断功率用于计算收益。")
    if (OUT/"validation/repeat_static.csv").is_file():
        repeated=data("validation/repeat_static")
        put(f"**独立复算**　从空目录重新生成 B00、49 个静态场景和 100 个 E1 决策条目，连同 4 份原型数据表共 {len(repeated)} 项。逐镜决策、三级通量及限值、两路温度等 [数值核对](validation/repeat_static.csv) 一致 {int(repeated.identical.sum())} 项。仅 baseline_stages.csv 的实际运行时间列不参与数值相等判断，另列文件字节是否一致。")
    if (OUT/"validation/clock_verification.csv").is_file():
        timing=data("validation/clock_verification")
        max_diff=timing.filter(regex="_error$").max()
        put(f"**全部动态时钟核对**　{len(timing):,} 个 [窗口](validation/clock_verification.csv) 从初始镜单和五档库存重建。按原时钟逐周期重选动作，核对实际执行的末态、初态标识、能量、温度、通量、延时和违反时长。相同判定且各项绝对差不大于 10⁻⁷ 的记录共 {int(timing.matches.sum()):,} 条。最大热量差 {max_diff['energy_mwh_error']:.2e} MWh、最大通量峰差 {max_diff['peak_kw_error']:.2e} kW/m²、最大 A/B 温峰差 {max(max_diff['peak_a_c_error'],max_diff['peak_b_c_error']):.2e} ℃。这些差值反映数值可复算性。")
        invalid=timing.groupby("window_s").known_over_while_invalid.sum()
        put(f"温流出域时，全场利用率留空，逐格保留其余有效屏的越线证据。{int(invalid.get(300,0))} 条原窗口与 {int(invalid.get(780,0))} 条延长窗口出现两种问题并存。首个发生时刻、有效屏最低余量、实际末态镜单及越线段数已写入计算索引。延长窗口与原窗口有重叠。")
    suite=OUT/"validation/project-junit.xml"
    if suite.is_file():
        suites=list(ET.parse(suite).iter("testsuite"))
        counts={k:sum(int(x.get(k,"0")) for x in suites) for k in ("tests","errors","failures","skipped")}
        ok=counts["tests"]-counts["failures"]-counts["errors"]-counts["skipped"]
        put(f"**项目回归**　共 {counts['tests']} 项，{ok} 项通过，{counts['failures']} 项失败，{counts['errors']} 项错误，{counts['skipped']} 项跳过。哈密专项与全项目的测试存在重叠，不能相加。见 [项目测试日志](validation/project-tests.log) 与 [哈密专项日志](validation/pytest.log)。")
    web=OUT/"validation/browser_checks.json"
    if web.is_file():
        checked=read(web)
        rows=read(OUT/"validation/browser_cases.json")
        if checked["ids"]!=[item["id"] for item in rows]:
            raise ValueError("浏览器验证批次不一致")
        put(f"**本机浏览器联调**　Chromium {checked['browser']} 实际发起 {len(rows)} 次本机计算，检查六个预设、25 种组合计数、配置变更警示、五层展开图、逐镜导出、历史恢复及无网络文件回放。见 [浏览器记录](validation/browser_checks.json)。")
        if all(checked.get(k) for k in ("circuit_order","local_background","invalid_csv","custom_reload",
                                         "dual_csv_online_offline","jumps","focus")):
            put(f"逐屏核过双路次序。仅 E1 采用 S1-P3 时，E1、W1 的中点分别为 735、1,000 kW/m²。缺屏顶的文件禁用计算，完整 CSV 可在本机保存并重新载入。在线和离线双点导出均为 −5、+45 kW/m²。两种回放分别核过 {checked['jumps']} 个关键时刻和 {checked['focus']} 处本帧极值。见 [试验编号及失败原因](validation/browser_cases.json)。")
        put(table(["界面试验","模式","档位","初态","镜数","静态 MW","事件初始越线","工况"],[
          [x["id"],"静态" if x["mode"]=="static" else "云散",x["scenario"],
           "旧镜单" if x["initial"]=="fixed_old" else "重算",fmt(x["count"],0),fmt(x["power"],6),
           "—" if "initial_over" not in x else ("是" if x["initial_over"] else "否"),yn(x["feasible"])]
          for x in rows]))
        if any(r.get("initial_over") is False and not r["feasible"] for r in rows):
            put("事件初始越线仅检查起点。重算镜单可使起点通过，云散瞬间仍可能突破局部复核线。工况列按完整窗口判定。")
    identity=OUT/"validation/baseline_identity.csv"
    if identity.exists():
        v=data("validation/baseline_identity")
        put(f"**旧入口**　原目录与独立复算的 [CSV 和数组对照](validation/baseline_identity.csv) 中，{len(v)} 项有 {v.equal.sum()} 项一致。原型沿用旧排序与指标文件，V3 的 28 组比较只按通过筛查的实际吸收 MW 排序。")
    if uid is not None:
        put("**界面与命令行**　同一工况、三档、每档三级网格。逐项比较点位、镜单、温度、流量、热流及限值，并从光学响应独立重建 q。")
        put(table(["试验","界面编号","命令行编号","格数","最大 ΔL","最大 Δq","三级复核"],[
            [key,group.ui.iloc[0],group.cli.iloc[0],fmt(group.cells.sum(),0),
             fmt(group.max_error_L.max(),9),fmt(group.max_error_cli.max(),9),yn(group.pass_check.all())]
            for key,group in uid.groupby("experiment")]))
        put("逐网格记录见 [输入与约束核对](validation/ui_cli_cells.csv)。")
    else:
        put("本目录尚无界面与命令行的成对记录，该项待验证。")
    if (OUT/"validation/batch_isolation.csv").is_file():
        rows=data("validation/batch_isolation")
        put("**旧单压力测试**　动态独立重算时按新场景生成云下镜单、盐温及分路流量。固定方案保留参考初态和初始越线。无效配置单列，后项继续。")
        put(table(["试验","场景","状态","初始镜单摘要","初始热状态摘要","初始越线"],[
            [x.experiment,x.scenario if pd.notna(x.scenario) else "无效",x.state,
             x.mask if pd.notna(x.mask) else "—",x.heat if pd.notna(x.heat) else "—",
             "—" if pd.isna(x.initial_over) else "是" if x.initial_over else "否"]
            for x in rows.itertuples()]))
    if (OUT/"validation/solver_states.csv").is_file():
        states=data("validation/solver_states")
        put(table(["测试编号","模型","停止状态"],[[x.test,x.model,x.status] for x in states.itertuples()]))
        put("仅 T-infeasible 的强制投入小模型得到不可行证明。修复次数到限、未找到可行候选、时间预算耗尽与缺数据分别记录，均不能据此推断哈密问题本身无解。")
    for stem, title in (("replay_difference","原时窗"), ("extended_replay_difference","延长时窗")):
        if not (OUT / "validation" / (stem+".csv")).exists():
            put(title+"整段回放尚未核对。")
            continue
        rows=data("validation/"+stem)
        folder="replays" if stem=="replay_difference" else "replays_extended"
        put(f"**{title}重放**　按保存的时钟、控制库和初始状态重复推进。下表显示 [复算绝对差](validation/{stem}.csv)。判定列对应原物理工况，点击编号进入离线回放。")
        put(table(["回放试验","工况","ΔMWh","Δ峰值 kW/m²","Δ温峰 ℃","Δ越线 s","Δ动作数"],[
            [f"[{x.experiment}]({folder}/{x.experiment}/replay.html)",yn(x.passed),fmt(x.energy_mwh,9),
             fmt(x.peak_kw,9),fmt(max(x.peak_a_c,x.peak_b_c),9),fmt(x.over_s,9),fmt(x.actions,0)]
            for x in rows.itertuples()]))
    put("## 09　工程结论、待补数据与复算入口")
    put("**模型支持的结论**　保留扇区化的决策方式，约束评估覆盖整圈和交叉串联的两路熔盐。静态多点优先试两个高度。云散时先验证本区能否释放足够通量，再确定扩区和预留。若恢复瞬间就超限，应在云散之前改变实际镜单。单纯缩短事后求解时间不能消除已经发生的超限。")
    put("**现场才能确认的结论**　未取得厂方核准 AFD、E/W 屏安装方位、屏内流向、单管偏流、热损、真实泵阀速率、镜面运动和联锁记录。不能据此规定现场允许延时、温度裕度、最小调度半径或设定运行档位。先用带版本的镜单和时序记录做历史事件盲测，再用现有同一组验算点和整镜复核对照厂方表。")
    put("E1、W1、W8 的管材暂按 N06625，外径 42.2 mm、壁厚 1.65 mm。热应力、腐蚀、管壁温度、盐膜温度的物理限值均留空。取得可追溯数据且各项具有相同有效域和受热面积基准后，才可逐项取最严值。吸收限值需除以吸收率再比较入射量。管周面与圆柱投影面积不同，需先建管周映射。见 [物理限值待填表](physical_limits_pending.csv)。")
    items=data("assumptions")
    put(table(["项目","暂用依据","性质","待确认","影响"],items[["项目","依据","性质","待补数据","影响"]].values))
    put("各暂代值及工程出处见 [假设清单](assumptions.csv)。厂方数据模式当前不可用。")
    put("**本轮代码**　下表采用相对于项目根目录的路径。源文件与结果校验值见 [manifest.json](manifest.json)。原始镜位、旧算法、旧回放和同学已有改动保留在原位置。")
    put(table(["文件或目录","影响与验证"],[
       ["cases/hami_v3/、src/cspaps/hami_v3/afd.py","统一版本、曲线、分屏查询、禁照和有效域"],
       ["hami_v3/common.py、provenance.py、baseline.py","B00 快照、KKS 与逐镜差值分解"],
       ["hami_v3/static.py、sweep.py、assignment.py、e1.py、height_audit.py","全场选点、工作线、整镜修复、多点收益与三级复核"],
       ["hami_v3/event_library.py、transient.py、events.py、event_audit.py","动态独立状态、动作时钟、五档库存与越线并集"],
       ["hami_v3/capacity.py、additional.py、audit.py、recovery.py、recovery_ui.py","扩区下界、误差、热平衡与长时回放"],
       ["hami_v3/jobs.py、server.py、src/cspaps/data/hami/","场景页、历史、结果绑定、逐格视图及导出"],
       ["src/cspaps/cli.py、hami_dashboard.py、scripts/run_hami_v3.sh","保留 APS 原入口，增加可选场景和批处理入口"],
       ["hami_v3/acceptance.py、verify_archive.py、catalog.py、figures.py、report.py、bundle.py、tests/test_hami_v3.py、scripts/check_hami_v3_ui.cjs、scripts/check_hami_v3_project.py","项目回归、浏览器验收、重放、索引、组会八图、报告及离线包"]]))
    put("**补充核算表**　[双点错位](dual_check.csv)　·　[五高度](profile_five_points.csv)　·　[独立截获积分](optical_closure.csv)　·　[移动云影扰动](moving_perturbations.csv)　·　[额定参数](rated_heat.csv)　·　[逐屏稳态平衡](static_heat_balance.csv)　·　[动态储热平衡](event_heat_balance.csv)　·　[时步加密](time_convergence.csv)")
    put("**事件追溯**　[时间轴，文件较大](timeline.csv)　·　[决策过程](decisions.csv)　·　[分批生效](batches.csv)　·　[各库存峰值](inventory.csv)　·　[三级网格](event_grids.csv)　·　[逐镜动作，压缩 CSV](mirror_actions.csv.gz)　·　[热点逐镜贡献，压缩 CSV](hotspot_kks.csv.gz)")
    put("[运行说明](README.md)　·　[静态汇总](static_compare.csv)　·　[云散试验](event_summary.csv)　·　[延长窗口](recovery_summary.csv)　·　[公式核对](formula_checks.csv)　·　[组会图册](figures/Hami-APS-V3.pdf)")
    put("**"+NOTE+"。** 本轮全部操作在本机离线运行，未接入设备。")


def render_html(markdown):
    """Render only the headings, links, paragraphs and tables generated by this module."""
    def inline(value):
        text=escape(value)
        text=re.sub(r"\*\*(.+?)\*\*",r"<strong>\1</strong>",text)
        return re.sub(r"\[([^\]]+)\]\(([\w./-]+)\)",r'<a href="\2">\1</a>',text)

    def cell(v, tag):
        val=v.strip()
        status="ok" if val=="通过" else "bad" if val in ("未通过","背景越线","无效") else ""
        return f'<{tag} class="{status}">{inline(val)}</{tag}>'

    menu=[]
    body=[]
    for i, block in enumerate(markdown.strip().split("\n\n")):
        if block.startswith("# "):
            title=escape(block[2:])
        elif block.startswith("## "):
            name=escape(block[3:])
            num=name.split("　")[0]
            menu.append(f'<a href="#s{num}">{name}</a>')
            body.append(f'<h2 id="s{num}">{name}</h2>')
        elif block.startswith("!["):
            caption,path=re.fullmatch(r"!\[(.*?)\]\(([\w./-]+)\)",block).groups()
            body.append(f'<figure><a href="{path}"><img src="{path}" loading="lazy" alt="{escape(caption)}"></a>'
                        f'<figcaption>{escape(caption)} · <a href="{path[:-3]}pdf">矢量 PDF</a></figcaption></figure>')
        elif block.startswith("| "):
            rows=[line[1:-1].split("|") for line in block.splitlines()]
            header="".join(cell(v,"th") for v in rows[0])
            data_rows="".join("<tr>"+"".join(cell(c,"td") for c in row)+"</tr>" for row in rows[2:])
            if any(len(r)!=len(rows[0]) for r in rows):
                raise ValueError("表格列数不一致 "+rows[0][0])
            body.append(f'<div class="scroll" tabindex="0"><table><thead><tr>{header}</tr></thead>'
                        f'<tbody>{data_rows}</tbody></table></div>')
        elif i==1:
            items=re.split("[①②③④⑤] ",block)[1:]
            body.append('<ol class="lead">'+"".join(f"<li>{inline(x)}</li>" for x in items)+"</ol>")
        else:
            body.append("<p>"+inline(block)+"</p>")
    template=(ROOT/"src/cspaps/data/hami/study.html").read_text(encoding="utf8")
    return (template.replace("<!--TITLE-->",title).replace("<!--NAV-->", "".join(menu))
            .replace("<!--NOTICE-->",escape(NOTE)).replace("<!--DATA-->","\n".join(body)))


def build_report():
    import shutil
    summary=build_index()
    make_figures()
    md=evidence(summary)
    html=render_html(md)
    shutil.copy2(ROOT / "docs/HAMI-V3.md",OUT / "README.md")
    (OUT/"report.md").write_text(md,encoding="utf8")
    (OUT/"report.html").write_text(html,encoding="utf8")
    manifest()
    links=set(re.findall(r'(?:href|src)="(?!#)([^"]+)"',html))
    missing=[link for link in links if not (OUT/link).is_file()]
    if missing:
        raise FileNotFoundError("报告链接缺失 "+", ".join(sorted(missing)))
    print(OUT / "report.html", len(summary), "experiments,", len(links), "assets",flush=True)


if __name__=="__main__":
    build_report()
