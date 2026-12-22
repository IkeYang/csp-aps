# 哈密一期 APS V3 复算与验收

**模拟 AFD，仅用于研究，未经哈密厂方核准。** 适用于已通盐、稳定运行的离线模型。所有动作、回执和云散均为仿真。本项目不向设备写入任何内容。

## 从哪里开始

在源码根目录 csp-aps 启动。浏览器打开 [静态瞄准与动态调度](http://localhost:8765/afd) 或 [验收报告](http://localhost:8765/afd/study/report.html)。通过下方 V3 gui 命令启动时，[历史原型](http://localhost:8765/classic) 用于原型回放。[首页](http://localhost:8765/) 进入 [V4](HAMI-V4.md)，可从限值试验页打开当前 V3 归档。旧视频和旧镜单保持原样。离线汇报可直接打开结果目录的 report.html、figures/Hami-APS-V3.pdf 和各试验的 replay.html，保留原相对目录。

项目已具备 Python 虚拟环境时只需运行最后一行。新环境使用 Python 3.10 以上，当前复算使用 3.11。离线安装时先准备包含项目依赖和构建工具的本地 wheel 目录。试验脚本使用 CPU 并将 BLAS、OpenMP、Numba 每个工作进程设为单线程。绘图需要中文字体，本机用 Noto Sans CJK SC。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --no-index --find-links /path/to/wheels -e ".[dev]"
bash scripts/run_hami_v3.sh gui --port 8765
```

镜表位于 cases/hami_phase1/，包括 case.yaml、layout.csv、kks_map.csv。镜表不存在时，bootstrap 调用 scripts/adapt_hami.py 从仓库上一级 APS2026.12.10进展 中的定日镜坐标及KKS编码.xlsx 转换。也可在建立新实验前执行下行。不要用新坐标表覆盖已冻结的 B00。

```bash
.venv/bin/python scripts/adapt_hami.py --xlsx "../APS2026.12.10进展/哈密50MW提资数据/哈密50MW提资数据/定日镜坐标及KKS编码.xlsx"
```

首次运行会保存工况快照与完整原型复算。当前默认输出根为 results/hami_v3/。为完全独立地重算，可以在下列命令前执行 `export HAMI_V3_OUT="$PWD/results/hami_v3_repeat"`。请用空目录表示新研究版本。复用目录时按编号恢复已有批次和求解时钟。用户单场景或批量计算始终另建 runs/时间戳-随机码/，每个组合有独立的三位序号。

## 常用命令

```bash
# 原型、两项最小案例、单场景、五档、配置文件
bash scripts/run_hami_v3.sh baseline
bash scripts/run_hami_v3.sh minimal
bash scripts/run_hami_v3.sh run --scenario S1-P3 S3-P0 S5-P3
bash scripts/run_hami_v3.sh five
bash scripts/run_hami_v3.sh run --config cases/hami_v3/S3-P3.yaml

# 冻结旧单压力测试，随后独立重算动态起点
bash scripts/run_hami_v3.sh run --scenario S1-P3 --fixed-old
bash scripts/run_hami_v3.sh run --mode dynamic --scenario S3-P0 --panel E2 --strategy D3 --permission all --phase -0.001 --delay 1
bash scripts/run_hami_v3.sh run --mode dynamic --scenario S3-P0 --panel E2 --strategy D4 --reserve .4 --delay 1

# 保留原有 APS 入口。省略 --afd 则运行旧版
.venv/bin/cspaps aps cases/hami_phase1/case.yaml --time "2026-06-21 13:42" --dni 800 --afd S3-P0
.venv/bin/cspaps realtime cases/hami_phase1/case.yaml --time "2026-06-21 13:42" --dni 800 --panel E2 --afd S1-P3
```

固定指定的旧试验可用 `--reference 试验编号`，从同一 --out 目录查找历史条目，检查输入签名、镜位与文件摘要。原型 B00 为默认参考。动态转动态时保留参考的云下镜单、温度和流量。界面和 CLI 的模拟参数默认值以各入口所选扇区为准，复算报告的基准动态时显式传 E2。D0 保持，D1 只投撤，D2 只调点，D3 联合，D4 预留。local / near / all 表示投撤权限。固定的 15 s 调度时钟与额外执行延迟分开。--lead 使用未来真值，仅作理想对照。--high-pump 为高流量对照。

## 完整研究

下面各批可顺序运行。一次完整运行可用 `bash scripts/run_hami_v3.sh full --workers 4`。报告使用保留的时钟与各批结果。全新计算会重新测量求解和复核耗时，临界延迟样点和耗时可能变化。报告分别记录测量和模型假设。需要精确复算原事件时使用保存的 experiment 编号。

```bash
bash scripts/run_hami_v3.sh baseline
bash scripts/run_hami_v3.sh scan
bash scripts/run_hami_v3.sh e1 --workers 4
bash scripts/run_hami_v3.sh events --workers 4
bash scripts/run_hami_v3.sh audit
bash scripts/run_hami_v3.sh recovery --workers 4
bash scripts/run_hami_v3.sh acceptance
bash scripts/run_hami_v3.sh replay E-S3-P0-D3
bash scripts/run_hami_v3.sh recovery-ui
bash scripts/run_hami_v3.sh verify --workers 6
bash scripts/run_hami_v3.sh test
bash scripts/run_hami_v3.sh project-test --workers 6
bash scripts/run_hami_v3.sh figures
bash scripts/run_hami_v3.sh report
bash scripts/run_hami_v3.sh bundle
```

运行 scan 扫描全场 25 组合、固定镜单、单屏限值、热修正和补充宽档。e1 冻结其余 15 区，按统一七点计算 G、H1、H2、H7。events 生成独立时钟和执行记录。audit 增加扩区、温流平衡、热流细查和扰动。recovery 从原先 240 s 延长到云散后 720 s。acceptance 复算代表性回放并检查已保存的界面与命令行配对记录。缺少浏览器配对记录时报告标为待验证。运行 report 会重建正式索引、八图和报告。最小案例无需完整扫描。

```bash
# 先在同一输出根启动本机控制台，并准备本地 Node、Playwright 与 Chromium
bash scripts/run_hami_v3.sh run --scenario S1-P3 S3-P0 S5-P3 --out "${HAMI_V3_OUT:-results/hami_v3}/validation/cli"
node scripts/check_hami_v3_ui.cjs 8765
.venv/bin/python -c 'from cspaps.hami_v3.acceptance import cli_ui; print(len(cli_ui()))'
# 如已按上文在另一目录执行 baseline、scan、e1，回到默认目录后核对
.venv/bin/python -m cspaps.hami_v3.verify_archive --compare-static results/hami_v3_repeat
```

浏览器脚本按真实页面操作六次，检查双盐路、背景屏、CSV 拒绝和恢复、回放关键时刻与极值。在 Node 找不到本地 Playwright 时将 NODE_PATH 设为含 playwright 的 node_modules 目录。可将 CHROMIUM_EXECUTABLE_PATH 设为本机浏览器可执行文件路径。cli_ui 输出 9 对网格结果，分别对应三个场景的三种分辨率。

verify 逐条复算原窗口和延长窗口，输出 validation/clock_verification.csv。首个恢复采样点、最后一段越线结束、末批生效各自保留。末态镜单编号按实际投入状态计算。对局部失去有效限值的窗口，保留有效屏越线与无效域两种记录。project-test 按模块分进程执行全项目测试，GUI 模块串行，共用一份 JUnit 汇总。test 是其中的哈密专项，两个计数有重叠。完整扫描 full 不自动启动浏览器或项目回归。已有正式清单后，单独 scan 在 static/ 更新静态索引，保留完整研究索引。

完成核对后再次执行 report 更新图表、报告与版本清单，再执行 bundle 生成 Hami-APS-V3.zip。组会包包含报告链接所需的全部文件、曲线配置、E1-B00 逐镜决策、静态镜单数组和主要复核表。项目源码、工程提资原件与全部试验过程目录保留在工作区。整包解压后打开 report.html，可离线使用关键回放。包内 SHA256SUMS 用于核对包内文件，manifest.json 记录完整工作区实验的输入、代码和结果校验值。组会包含 KKS 等项目资料，仅供本机离线查阅。

## 界面复查

1. 首次选择 S3-P0，检查原始 1,000、工作 938、复核 950 kW/m²。维持北京时间 2026-06-21 13:42 和 DNI 800 W/m²，点击开始计算。然后选 S1-P3，检查屏中 735 和两端 630，再计算并导出。查看历史回放可恢复原配置。
2. 在高级设置中选择严重程度、形状、幅度、应用屏和背景。按需打开温度、流量、联合修正。如果未提供预览热状态，仅显示空间曲线。温流预览值不参与实际迭代。
3. 批量对比按档位、形状与作用范围组合，展开后核对组合数。结果页保留失败原因。改动配置后，旧结果保持原试验编号、曲线和镜单。点击展开图可查看同位置的 q、L、两条线、余量和主要贡献扇区。
4. 动态调度先设置调点扇区、投撤范围、策略、相位、延迟和云散过程。选择压力测试时明确选定历史来源。时间轴保留跳变前后光斑。温度曲线取五档库存的峰值包络，逐屏表显示每屏 2,000 kg 档。点击云散前、云散起始、首批生效、利用率或两路峰温跳到对应帧。点击本帧最大入射、最高复核利用率、最小余量查看实际位置，三者可能分离。

## 数据和口径

| 位置 | 用途 |
| --- | --- |
| cases/hami_v3/afd_presets.yaml、S3-P3.yaml | 版本化场景与单场景配置 |
| cases/hami_v3/profile_example.csv、approved_table_template.csv | 自定义曲线样例、厂方提资模板。核准表模式未启用 |
| cases/B00/、B00-original/、manifest.json | 冻结版本、输入、求解器、原工况、哈希与原报告差异 |
| baseline.csv、baseline_stages.csv、mirror_power_delta.csv、sector_crosswalk.csv | 原型差异、五阶段功率、逐镜归因与 E1 北向口径 |
| afd_comparison.csv、afd_scenarios.csv、afd_profiles.csv | 按 experiment 关联配置、功率、热量、通过与失败、相对路径、逐屏曲线 |
| static/、static_compare.csv、E1/、same_height.csv | 全场场景、E1 固定背景主表、候选、逐镜高度、同点选镜差 |
| events/、event_summary.csv、timeline.csv、batches.csv、mirror_actions.csv.gz | 原窗口、代表事件逐帧和按 KKS 记录的生效动作 |
| recovery/、recovery_summary.csv、recovery_windows.csv | 延长轨迹、判定与非连续通过段。原初态的后段轨迹与原事件按 parent 连接 |
| replays/、replays_extended/ | 含完整时钟和网格的原、延长离线回放 |
| control_capacity.csv、reachable_capacity.csv、hotspot_sources.csv、hotspot_kks.csv.gz、power_matrix.csv | 扩区下界、热点逐镜来源、去向及来源矩阵 |
| static_heat_balance.csv、event_heat_balance.csv、time_convergence.csv、moving_perturbations.csv | 焓升、储能、数值积分和扰动 |
| assumptions.csv、physical_limits_pending.csv、circuits.csv | 待确认资料和两路串联顺序 |
| validation/、formula_checks.csv、figures/、report.md、report.html | 回归日志、验算、图册与可点击报告 |

全场网格用圆柱表面单元中心点。q 和 AFD 都是未乘吸收率的入射 kW/m²。静态光学功率采用运行网格积分，复核网格与审计网格另列。温度依次沿 A 路 E1–E4、W5–W8 和 B 路 W1–W4、E5–E8 传递。事件热量以 MW 和实际秒数积分，除以 3,600 得 MWh。只有相同窗口、相同控制权限和约束下的通过方案可作收益比较。未通过条目的诊断量只用于定位原因。

各曲线的源、版本、单位、作用屏和文件哈希由统一解析器冻结。CSV 逐屏输入 panel,u,value,type,unit,forbidden，绝对值为 absolute 与 kW/m2，无量纲为 shape 与 1。各屏需严格递增覆盖 0 至 1。零值写明 forbidden=true。模拟热修正仅是研究假设，不能代替 N06625 材料关系。屏缝、实际流量和通量扫掠仍待核查。

镜表、坐标、KKS 和离线回放含项目资料，保存在本机，按项目资料权限管理。
