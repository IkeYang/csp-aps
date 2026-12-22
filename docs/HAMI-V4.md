# 哈密一期智能镜场调度与吸热器数字孪生系统 V4.0

**内部离线仿真**。适用于已通盐的稳定集热时段。所有 AFD、云影、泵响应、执行与回执时钟均为研究输入，未经哈密厂方核准。镜位、KKS 和调度依据仅限授权人员使用。没有设备控制接口。入口为 [三维调度](http://localhost:8765/)，产品仅包含 APS。

## 从一次事件开始

1. **恒流保持**。选择“恒流保持”并运行，或从“更多验证工况”打开已归档的 A。A 与 B 的突然云散轨迹相同。A 保持 13,731 面，额外动作 0。另有持续时间更短的 `short` 工况。
2. **慢泵云散**。打开 [B 的同格跟踪](http://localhost:8765/?run=V4-20261219-001933-247ad2&t=112&branch=hold&view=risk&issue=75)，或启动 B，定位到第 75 秒，点击“研判详情”和“在三维中追踪同一格”。第 82 秒比较两个分支，到第 83 秒逐帧对照生效前后。第 112 秒切换“原方案保持”和“智能 APS”，观察同一格 FD 与复核线、另一热点、A 路流量与 W8 下游温峰。
3. **选同一批镜子应对多种盐量**。在 [G 的策略对比](http://localhost:8765/?run=V4-20261219-002158-346d88&view=compare) 查看最低保留镜数和热量差。打开“步长与库存复核”，检查 1,500 至 2,500 kg/屏五档库存和 0.25 至 0.0625 s 三个步长。恢复和撤出使用同一份镜单。B 的 125 面动作在小库存下超温，G 用 250 面取得 15 组离散通过结果。
4. **在控制台放云**。选“放置云影”后在镜场点击中心，设置半径、速度、方位角、衰减深度和泵。选择日期、AFD 曲线、作用屏和 E1 单点或双点。点击“运行 APS 仿真”。参数改变后待算提示保留，旧图仍属上一个归档。故意把分路流量数据年龄调到 45 s，可验证本次无法评估。用“返回已归档的上次结果”明确恢复旧工况。
5. **看一整天**。从 [单日计划](http://localhost:8765/?run=V4-20261219-001933-247ad2&view=day&day=DAY-20261219-010636-684dee) 选离散时刻并重新运行。生成日计划时可试设额外点间目标 0、2 或 5 kW/m²。每次独立归档，表中的“余量”分起点和区间两项。区间包括下一镜单生效前的旧单状态。橙色表示该段已提前换单。可导出所有时刻的 CSV 和 NPZ。
6. **从动画回到依据**。回放工具支持左拖旋转、滚轮缩放、右拖或 Shift 拖动平移、WASD 和 Q/E 移动、空格播放、左右键逐帧。双窗口可按本次发布向前看 30、60、120、180 s，也可在同秒对照保持与 APS。点击塔顶或右侧热图查看横向剖面、主要贡献镜及反查镜号。机位 1–8 与保存的自定义路径可提交“渲染中心”。“导出”提供事件报告、逐镜和逐格表、加密判定表及断网回放。

这些直链对应本机归档。新环境重算时，运行编号由程序重新分配。用 `cases/hami_v4/release.json`、`results/hami_v4/showcase.json`、`sampler.json` 与 `expanded.json` 查本批编号。

### 从成片核对调度动作

- [分批时机 T](http://localhost:8765/?run=V4P-20261219-030554-014e37&view=timing) 沿用 G 的 250 面 E1 镜。假设每秒最多 11 面、每批 8 秒后生效。第 148.5 秒，原时机与重排分别生效 29 批和 44 批。把两次请求从 90、135 秒提前到 75、120 秒，W8 最高出口温度从 565.077 降至 564.784 °C。只与通过联合复核的模拟预撤方案比较热量。
- [改瞄轨迹 M](http://localhost:8765/?run=V4M-20261219-032740-ebf29a&view=slew) 沿用 combined 的 12 面镜，两次转动期间保持在投。点击“看回瞄”，再点曲线检查 139 至 143 秒。第 142.28125 秒，在 E1 网格 44567 处，两种轨迹的复核余量分别为 +32.725 和 +0.347 kW/m²。该结论限于 2,000 kg/屏的名义库存，1,500 kg/屏会在 W8 超温。
- 打开[《回瞄途中》第 865 帧](http://localhost:8765/?run=V4M-20261219-032740-ebf29a&view=movie&clip=FILM-20261219-034632-f994e8&frame=865)或[《分秒之间》第 922 帧](http://localhost:8765/?run=V4P-20261219-030554-014e37&view=movie&clip=FILM-20261219-031032-ced358&frame=922)。在渲染中心可切换工程片与展示片，分章或逐帧查看，复制当前帧链接。点“定位到三维”会恢复该帧的仿真秒、相机、镜单与对照分支。影片内时间按分镜变速，禁止用影片进度比例换算事件秒。
- 泵目标刷新周期与积分步长分开设置。G 的原指令在 0.25、1、2 s 刷新下通过，5、15 s 刷新下的最高出口温度为 565.998、569.012 °C。分别重算调度后降至 564.331、564.954 °C，两种情况下最低均保留 13,306 面。见 `validation/sampler/results.csv`，温度取 1/128 s 复核。

## 计算前选限值

1. 在工况栏打开[曲线与批量](http://localhost:8765/?run=V4-20261219-001933-247ad2&view=afd)。如果从 B 开始，现场景为 S3-P0、只修正 E1、随流量变化。要做全屏固定限值对照，先点“恢复原型”，确认全 16 屏、固定限值和 β = 0.10。切换上方预设只改变曲线，保留当前作用屏和热状态设定。
2. 选择 S1-P3。观察管屏的底、中、顶应显示 630、735、630 kW/m²。切换“五档对照”看相同形状，也可切换“五种形状”保持同一标称均值。点击曲线或滑动高度读取原始、求解和整镜限值。通过“选屏、CSV 与修正系数”自定义屏组及曲线。保存的场景仅留在当前浏览器，可以导出曲线和批量输入。
3. 温流修正可代入当前回放帧或手动试算。预览状态只用于查表。实际运行按分路流量和逐屏盐温重新查询。切换到背景屏时只显示该屏适用的曲线。点击“应用场景”后再运行 APS 仿真，按新的运行编号打开三维、导出报告或选取渲染任务。断网版显示该帧的 48 行归档值，离散单元中心与物理端点有差别。
4. 选择“批量对照”，每批可选 1 至 25 条模拟曲线。选择“按新场景重算镜单”或“固定当前归档的起始镜单”。固定模式锁住 KKS、投撤状态和坐标，要求旧归档的时刻、DNI、可用性、模式和初始分路流量一致。动态分支仍会重新调度。后台逐条封存，关掉浏览器后可从已存批次重开。若某项配置无效，该项保留原因，其他项继续。
5. 打开[重算批次](http://localhost:8765/?run=V4-20261219-001933-247ad2&view=batch&batch=BATCH-20261219-020943-8e7485)，选配[固定原单批次](http://localhost:8765/?run=V4-20261219-001933-247ad2&view=batch&batch=BATCH-20261219-020812-03014c)，点击各行返回对应归档。只有输入及场景摘要一致才按行配对。S1-P3 固定初始镜单为 13,731 面，最紧余量 −259.745 kW/m²。重算起点为 12,348 面，余量 +7.079 kW/m²。此对照均用全屏固定限值。B 与 G 的 E1 受流量修正，不能混作同一组。跨档位功率差只用于说明对假设的敏感性。

## 安装和运行

### 本机与独立交付包

已安装的本机在工程根目录执行以下命令。V4 独立服务包含 `/afd`。历史原型 `/classic` 随 V3 兼容启动器提供。两个启动器使用同一套 V4 计算和归档，同一端口只启动一个。

```bash
bash scripts/run_hami_v4.sh gui --port 8765
# 需要历史原型入口时使用以下兼容启动器
bash scripts/run_hami_v3.sh gui --port 8765
```

交付包可用以下方式打开。本机包位于 `results/hami_v4/delivery/`。

| 文件 | 用途与边界 |
| --- | --- |
| `Hami-APS-V4-demo.zip` | 解压后用新版 Chrome 或 Edge 打开 `index.html`。自包含回放与报告无需服务，计算与渲染入口只在本机服务中提供。内含镜号和项目资料 |
| `Hami-APS-V4-source.zip` | Linux x86_64、CPython 3.11、能使用 venv 的 Python 及本机系统库。含源码、B00 工程快照、预设、依赖轮包、复算样例和日志摘要 |
| `Hami-APS-V4-render.zip` | 可选 Blender 独立 Python 环境和 CUDA 12 显存探测依赖。与源码包解压在同一级目录。需要系统字体及 FFmpeg |
| `Hami-APS-V4-studio.zip` | A、B、G、T、M 各含工程片、展示片、可编辑 Blender 场景、配乐、仿真与视频时钟。与源码包同级解压即可在安装后的控制台回看，无需安装 Blender。重建时使用渲染依赖包 |
| `Hami-APS-V4-show.zip` | 精简展示影片与模拟声明，去除内部仪表、逐镜数据和调度参数。画面可辨认项目布局，外发仍需授权 |

```bash
cd Hami-APS-V4-source
sha256sum -c SHA256SUMS
bash scripts/install_hami_v4.sh
bash scripts/run_hami_v4.sh run --case B
bash scripts/run_hami_v4.sh gui --port 8765
```

新机器若找不到 `python3.11`，可设置 `HAMI_INSTALL_PYTHON` 指向已有 3.11 解释器。脚本使用 `--no-index`，创建独立的 `.aps-v4`。非交付包场景在本地源码中可执行以下命令。依赖缺失时可配置可用的 PyPI 镜像。新检出仓库中若没有冻结数据，请把有授权的项目坐标表转换为 `cases/hami_phase1/layout.csv` 和 `kks_map.csv`，再生成 B00，或还原交付包内配套的输入快照。既有用例优先沿用冻结表，不能在旧编号上换数据。

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -e . pytest
# 只对缺少镜位与 KKS 的新工程运行
.venv/bin/python scripts/adapt_hami.py --xlsx "/path/to/定日镜坐标及KKS编码.xlsx"
# 仅当尚未建立 B00 基准时
bash scripts/run_hami_v3.sh baseline
```

`HAMI_V4_OUT` 可指定全新的独立输出目录。它只隔离 V4。`HAMI_V3_OUT` 另设时须包含配套 B00。`HAMI_PYTHON` 可指定主解释器。脚本从源码根目录加载 `src`。本地服务仅监听回环地址。完整项目的 Streamlit、PySCIPOpt 等可选开发依赖沿用 `pyproject.toml`，离线核心包不依赖这些前端或求解器。

### 复现输入与主要实验

```bash
bash scripts/run_hami_v4.sh run --case A
bash scripts/run_hami_v4.sh run --case B
bash scripts/run_hami_v4.sh run --case G
bash scripts/run_hami_v4.sh run --case combined
bash scripts/run_hami_v4.sh run --config cases/hami_v4/custom-cloud.json
bash scripts/run_hami_v4.sh run --case W-guard
bash scripts/run_hami_v4.sh batch --config cases/hami_v4/afd-sweep.json
bash scripts/run_hami_v4.sh batch --config cases/hami_v4/afd-fixed.json
bash scripts/run_hami_v4.sh day
bash scripts/run_hami_v4.sh day --day-buffer 2
```

`--config` 接受 JSON 工况字段。复算导出的 `input.json` 时先提取其 `cfg`。`--case` 和 `--config` 同时使用时，配置覆盖预设的同名字段。以下命令使用本次生成的编号替换变量。未执行 `refine` 时，收益显示为原始时间步长下的模型对照。完成加密复核后，若任一参与比较的分支未过，界面、事件报告和加密判定 CSV 都屏蔽收益。原始 `comparison.csv` 作为初次计算记录保持不变。

```bash
run_id=V4-20261219-002158-346d88
day_id=DAY-20261219-010636-684dee
bash scripts/run_hami_v4.sh refine "$run_id"
bash scripts/run_hami_v4.sh offline "$run_id" --output results/hami_v4/exports/G.html
bash scripts/run_hami_v4.sh day-export "$day_id"
bash scripts/run_hami_v4.sh import E-S3-P0-D3
```

使用交付的 11 份归档时，保留默认输出路径才能读到已有父事件及试验。运行以下命令会新建时间轴，不覆盖旧记录。需要独立复算 B 或 G 时，可对单条命令设置 `HAMI_V4_OUT="$PWD/results/repeat"`，再将两份运行目录传给 `scripts/check_hami_v4_reproduction.py`。

```bash
unset HAMI_V4_OUT
g=V4-20261219-002158-346d88
bash scripts/run_hami_v4.sh timeline "$g" --trial EXEC-20261219-022820-de8481 --pace PACE-20261219-025413-cae3a1
bash scripts/run_hami_v4.sh slew V4-20261219-002313-8e6aa5
# 另开 16 面/批的试验，原封存的 T 为 11 面/批
trial=$(bash scripts/run_hami_v4.sh execute "$g" --config cases/hami_v4/execution.json | tail -1 | cut -d' ' -f1)
bash scripts/run_hami_v4.sh pace "$g" --trial "$trial"
```

使用 `--refinements` 选项可同时逐项比对固定指令的采样与汇总。T、M 在生成时自动复核。B、G 重算后须先在相同输出目录执行 `refine 新编号`。示例中将新编号赋给 `replay`，归档路径按实际输出目录填写。

```bash
HAMI_V4_OUT="$PWD/results/repeat" bash scripts/run_hami_v4.sh refine "$replay"
PYTHONPATH="$PWD/src" .aps-v4/bin/python scripts/check_hami_v4_reproduction.py \
  results/hami_v4/runs/V4-20261219-001933-247ad2 "results/repeat/runs/$replay" --refinements
```

`afd-fixed.json` 绑定本次归档 B 的编号和场景文件 SHA-256。若在空的 `HAMI_V4_OUT` 中运行，请先重算 B，从本机批量对照界面选择新的归档并导出输入。V3 存档导入需要同一份 V3 结果库、试验摘要和对应控制库。打开 `/afd` 选一条现有归档，点击“在三维中打开本次计算”。旧工况缺少的预测分支不会补造。完整 V3 扫描与五档命令见 [V3 操作说明](HAMI-V3.md)，既有计算目录应保留，新研究请用新路径。

| 工况 | 关键差别 | 读数目的 |
| --- | --- | --- |
| A / B | 同一次突然云散，恒流或降流慢恢复 | 保持是否仍可行 |
| C / D | A / B 再加 45 s 临时补投请求、150 s 撤回请求 | 隔离补投和降流的影响 |
| G | 同 B，0.25 s 步长，联合筛查五种库存 | 一份动作计划同时对五档有效 |
| T | G 的固定镜组分 23 批撤出、23 批恢复 | 比较原始时机和重排时机 |
| combined | S2-P1，盐温与流量双修正 | 两点改瞄与恢复 |
| M | combined 的原始指令，平滑转动与到位切换 | 检查回瞄途中经过的网格 |
| P-025、P-1、P-2、P-5、P-15 | 模拟泵目标刷新 0.25、1、2、5、15 s | 区分控制更新与积分精度 |
| clear / short | 晴空或短时遮挡、恒流 | 检查无需额外动作的工况 |
| E-time / E-space | 145 s 执行延迟或大云影 | 区分赶不上和允许调整的范围不足 |
| W-near / W-all / W-guard | 900 s 大云影，三区、放宽撤镜范围、加联合筛查 | 观察步长翻转和额外撤镜能力需求 |
| F-age / F-domain / F-timeout | 过期流量、出域状态、预算为零 | 拒绝建有效结果，保留失败原因 |

### 批量复核和数值追踪

```bash
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HAMI_V4_WORKERS=3
py=.venv/bin/python
# 离线交付目录改用 py=.aps-v4/bin/python
bash scripts/run_hami_v4.sh audit
bash scripts/run_hami_v4.sh sensitivity
"$py" scripts/check_hami_v4_scope.py
# 用上一条命令打印的目录
scope=results/hami_v4/scope/SCOPE-20261219-004144-024d27
"$py" scripts/check_hami_v4_scope_margin.py "$scope"
"$py" scripts/check_hami_v4_evidence.py "$day_id" --index results/hami_v4/audits/AUDIT-20261219-001906-5b8e36/index.json --scope "$scope"
"$py" scripts/check_hami_v4_day.py "$day_id" --period 30
"$py" scripts/check_hami_v4_schedule.py DAY-20261219-002030-95e8b6 "$day_id"
"$py" -m pytest -q tests/test_hami_v4.py
HAMI_VALIDATION_DIR="$PWD/results/hami_v4/validation" bash scripts/run_hami_v3.sh project-test --workers 2
node scripts/check_hami_v4_ui.cjs 8765
node scripts/check_hami_v4_batch.cjs 8765
"$py" scripts/check_hami_v4_batch.py
"$py" scripts/check_hami_v4_prefix.py
"$py" scripts/check_hami_v4_boundary.py
"$py" scripts/check_hami_v4_convergence.py
"$py" scripts/check_hami_v4_substeps.py
"$py" scripts/check_hami_v4_sampler.py
"$py" scripts/check_hami_v4_paced.py
"$py" scripts/check_hami_v4_slew.py V4M-20261219-032740-ebf29a
"$py" scripts/check_hami_v4_film.py
node scripts/check_hami_v4_paced.cjs 8765
node scripts/check_hami_v4_slew.cjs 8765
node scripts/check_hami_v4_film.cjs 8765
```

审计编号每次不同。`check_hami_v4_schedule.py` 需要两份镜单 ZIP 及其加密复核，并要求同一时钟、DNI 和镜序。`check_hami_v4_evidence.py` 独立把展示网格积分成各屏吸收功率，用矩阵指数重算两路热惯性，核对逐屏能量残差、固定格逐镜加和及所有时刻的镜单导出。`check_hami_v4_reproduction.py 原归档目录 新归档目录` 对比计算内容，跳过任务号、实测耗时和静态数组容器文件摘要。全项目回归在完整研发环境执行。浏览器测试另需本机 Node、Playwright、Chromium、V3 试验及本批 `showcase.json` 和 `expanded.json`，可用 `CHROMIUM_EXECUTABLE_PATH` 指定浏览器。

`check_hami_v4_batch.cjs` 经实际界面提交、导出并重开结果。可在端口后依次传入重算和固定批次编号。`check_hami_v4_batch.py` 使用 `cases/hami_v4/release.json` 下的重算、固定和异常注入三个编号。可用 `--index` 指定另一份清单，或 `--cli-only` 仅核对命令行的 36 个网格。输出在 `validation/afd-batch/`。`prefix` 穷举 B 和 G 给定时刻、给定队列上所需的撤镜数。`boundary` 与 `convergence` 依次用新的整镜叠加、连续泵目标和独立积分复核边界。`substeps` 固定六个事件的原动作，把时间网格细分至 1/128 s。后一组还需要 `expanded.json` 对应的扩区归档。

### 重建图册和离线交付

在完整研发目录执行。图册依赖全部原始研究归档、复核记录、浏览器截图与影片关键帧。源码包面向核心功能的离线运行及新试验，包含 B00 和 11 个 V4 参考归档。演示包收录 13 个代表事件、12 个 AFD 对照回放、两套日计划、报告与数值证据。解压到新目录后，打开 `index.html`。每份包均有内部校验表，`delivery/SHA256SUMS` 核对压缩包和报告。

```bash
export PYTHONPATH="$PWD/src"
.venv/bin/python scripts/report_hami_v4.py
node scripts/render_hami_v4_report.cjs results/hami_v4/delivery
.venv/bin/python scripts/package_hami_v4.py source demo
# 有配套依赖文件和已验收影片时可另建以下包
.venv/bin/python scripts/package_hami_v4.py render studio show
(cd results/hami_v4/delivery && sha256sum -c SHA256SUMS)
target=$(mktemp -d)
unzip -q results/hami_v4/delivery/Hami-APS-V4-demo.zip -d "$target"
node scripts/check_hami_v4_delivery.cjs "$target/Hami-APS-V4-demo"
```

### Blender 和资源边界

```bash
# 交付包的独立安装，CPU 渲染可省略 --gpu
bash scripts/install_hami_v4.sh --render --gpu
export HAMI_V4_RENDER_WORKERS=3
bash scripts/run_hami_v4.sh render "$run_id" --config cases/hami_v4/film-preview.json
bash scripts/run_hami_v4.sh render "$run_id" --config cases/hami_v4/film.json
bash scripts/run_hami_v4.sh render V4P-20261219-030554-014e37 --config cases/hami_v4/film-paced.json
bash scripts/run_hami_v4.sh render V4M-20261219-032740-ebf29a --config cases/hami_v4/film-slew.json
```

只回看已有影片时，把解压出的 `Hami-APS-V4-studio` 和 `Hami-APS-V4-source` 放在同一目录。其他安装位置可设置 `HAMI_STUDIO_KIT` 指向包含 `studio.json` 的文件夹。程序逐个匹配运行编号、场景和帧时钟的摘要。新计算的同名工况有独立编号，不能套用旧片。

Blender 4.5.4 轮包使用 NumPy 1.26.4，主仿真环境为 NumPy 2.4.6。既有本机默认从 `~/.cache/cspaps-blender/bin/python` 读取 Blender，可用 `HAMI_BLENDER_PYTHON` 覆盖。编码依赖 `ffmpeg`、`ffprobe`、H.264 与 AAC。中文字体默认为 Noto Sans CJK Regular / Bold，可用 `HAMI_CJK_FONT`、`HAMI_CJK_BOLD` 指定。数字字体使用系统 DejaVu Sans Mono。

计算与视频作业分开排队。Linux 下默认计算线程运行于前约三分之一可用核，最多 8 核。渲染使用独立的约四分之一，最多 6 核，降低优先级。主机与 cgroup 可用内存取较小者，再预留总量四分之一、最多 24 GiB，并检查新任务预计需要的内存与磁盘空间。CuPy 短进程探测显存，当空闲量至少 5 GiB 且不低于 43% 才列为候选。可用 `CUDA_VISIBLE_DEVICES` 再限制。未能可靠探测显存时使用 CPU。`HAMI_V4_RENDER_WORKERS` 限制并发渲染任务数，`HAMI_V4_WORKERS` 限制日计划工作进程。实际可用核还受外部任务、CPU 亲和及服务配额影响。

在“渲染中心”选剧情、预设机位或已保存路径。任务独占本地渲染锁，可在一帧结束后暂停。续渲要匹配原场景摘要、运行编号、工程构建代码和帧时钟。CLI 也可传入仅含 `{"resume":"FILM-…"}` 的 JSON 文件。中间 PNG 留在原任务目录供续渲，交付包不含缓存帧。影片使用非匀速仿真时钟。按 `clock.json` 中 `video_frame`、`requested_s` 和 `sim_s` 查帧，比较窗口的参考帧另存于主帧之后。工程状态从原始结果读取，地貌、云体、散焦角和光路视觉表达为示意。

## 模型和可追溯边界

- 镜表以 14,500 个有 KKS 的候选位置为基线，E1 约 1,290 面。支持按 KKS 禁用。理想中心命中，保留太阳盘和斜率导致的有限光斑。塔顶显示 192×48，另以 384×96 和 768×192 对完整镜单复核。整镜投撤和跨屏光斑都作用于全周。
- A 路经过 E1 → E2 → E3 → E4 → W5 → W6 → W7 → W8。B 路经过 W1 → W2 → W3 → W4 → E5 → E6 → E7 → E8。屏内上下流向、联箱和支路仪表待签发图确认。
- 相同位置同一时刻，物理余量为 `AFD − FD`，整镜复核余量为 `0.95 × AFD − FD`。`0.938 × AFD` 为连续求解工作线。三项分别计算，最大 FD、最大利用率、第一处越线和最小余量可在不同位置。吸收率 0.95 只用于吸收功率积分。
- 五档标称平均值 700、850、1,000、1,150、1,300 kW/m²。P0 恒定，P1 与 P2 高度方向相反，P3 与 P4 的中部取值相反。选定管屏与背景分开解析。`cases/hami_v3/afd_presets.yaml` 及 `profile_example.csv` 提供模板。CSV 需给出屏名、相对高度、数值、单位和形状或绝对值类型。厂方数据库未接入，显式请求核准限值将被拒绝。
- 以每屏入口与出口平均盐温作为修正代理。归一温度 θ = (T − 290)/275，分路相对流量 r = ṁ/426.8。启用时乘以 `1 − aθ` 和/或 `1 − b(1 − r)`。模拟域为 0 ≤ θ ≤ 1 和 0.25 ≤ r ≤ 1。B 只对 E1 启用流量修正，a、b 默认 0.10。入口 290 °C，初始各路 426.8 kg/s，按各路末屏出口 565 °C 筛查。库存为单屏全混等效盐量，未另建管壁热容和风损。
- 天气由地面节点逐镜透过率线性插值得到，云体几何仅用于展示。短事件冻结起点的太阳几何，日计划按时刻更新太阳与 DNI。泵目标默认取基准镜单的分路负荷比例，设 25% 下限，三种策略共享外生泵过程。B 的泵延迟 9 s，增流 0.55、降流 2.2 kg/s²。实际泵转速、泵出口流量与单管流速需要独立采集。自定义曲线给分路目标，仍经过时延和爬坡约束。
- 每 15 s 重新评估未来 180 s。先预测原计划，若满足约束可零动作。否则筛查暂缓预排补投、改瞄、撤镜和联合调整。按窗口吸收热量优先、同热量时少动镜，滚动执行当前决定。E1 为主要改瞄范围，扩区试验只扩大投撤许可。候选有限，不能宣称全局最优或数学最小调镜数。
- 8 s 请求至生效分段为模拟时序，回执晚 0.2 s。生效前继续使用旧光斑，生效后用新光斑，同秒保留左右两帧。连续扫掠、通信失效和终端并发容量待现场验证。实际计算秒数与设定时序分别记录。尾段要求无待执行动作、回到原镜单、光照与流量恢复、出口可用且末 30 s 变化不超过 0.1 °C。未完成恢复的分支标为截断，不参加热量比较。
- T 在端点模型外增加分批、限速、拒动和回执检查。M 仅对始终在投的改瞄镜做轨迹复核，以镜面法向最短弧和五次曲线近似运动，运动段按 1/32 s 显示、1/64 s 校核。两项试验分开进行。撤镜与回投扫掠、轴系驱动极限和真实丢包机制均未验证。
- 静态只按晴空单日的不同时间给起始镜单。以输入时刻的 DNI 对 Meinel 曲线归一化，太阳高度至少 10° 时每 15 分钟一个参考点，中点和切换前旧单均重算。临界段最多二次细分，提前换用下一镜单需复核起点及点间。额外预留用于选择需要加密与试切换的区段，不修改设备限值。启动、排空、停机及换单运动学未模拟。

## 目录和维护

| 路径 | 用途 |
| --- | --- |
| `src/cspaps/hami_v4/spec.py`、`plans.py`、`day*.py` | 参数、静态解缓存、单日计划与逐镜导出 |
| `sky.py`、`field.py`、`physics.py`、`inventory.py`、`dispatch.py` | 云真值和预报、光学、泵与热惯性、联合库存与滚动动作 |
| `archive.py`、`exchange.py`、`legacy.py`、`refine.py` | 摘要校验、三维与 Blender 共用数据、旧归档还原和独立加密复核 |
| `execution.py`、`paced.py`、`timed_scene.py`、`slew.py` | 逐批发令与回执、同组重排、四分支时间轴、改瞄运动复核 |
| `server.py`、`resources.py`、`src/cspaps/data/twin/` | 回环服务、队列、资源限制、WebGL 场景和交互 |
| `batch.py`、`src/cspaps/data/twin/study.js`、`batches/<批次号>/` | 限值预览、固定或重算起点、独立回放、带摘要的 `result.json` 与 `afd_comparison.csv` |
| `movie.py`、`shots.py`、`compose.py`、`scripts/hami_v4_blender.py` | 任务控制、分镜时钟、双版编码和场景构建 |
| `results/hami_v4/runs/<编号>/` | `input.json`、`manifest.json`、`scene.json[.gz]`、`mirrors.csv`、`actions.csv`、`decisions.csv`、`candidates.csv`、`comparison.csv`、`inventory.csv`、`timeline.csv`。拒绝项保留 `failure.json` |
| `results/hami_v4/refinements/<编号>/` | 固定动作的 `samples.csv` 和 `result.json`，与原场景摘要配对 |
| `days/<编号>/`、`films/<运行号>/<任务号>/` | 单日 CSV、`schedule.zip`、视频、`editable.blend`、帧时钟、校验和分镜预览 |
| `validation/`、`audits/`、`sensitivity/`、`scope/`、`delivery/` | 独立复核、交互记录、数值实验、扩区、交付与文件摘要，均位于 V4 结果根目录 |

优先补齐一次完整多云事件的同步 DNI、流量、泵阀、温度、镜单与动作回执，以及正式镜表与管屏流路图。设备侧需要明确 AFD 的面基准、适用域、并联管数与偏流、壁温和应力准则。详细材料冲突、时间戳和待确认项见 [资料核对](HAMI-SOURCES.md)。
