# CSP-APS · 哈密一期镜场瞄准策略

[三维调度](http://localhost:8765/) · [V4 操作与复算](docs/HAMI-V4.md) · [会议及提资核对](docs/HAMI-SOURCES.md) · [原型资料](docs/HAMI-PHASE1.md)

## 哈密一期实时数字孪生系统 V5

V5 将实时数字孪生作为产品主体，APS 负责单日静态基准镜单和滚动动态研判。首页默认零配置进入虚拟实时监视，支持实时三维、16 屏热流、两条串联盐路、前视预测、动作证据、日计划归档、案例回放和 Blender 离线渲染。没有年度计算，也没有设备控制接口。

完整口径、资源边界、启动方式和现场资料缺口见 [HAMI-V5 工程说明](docs/HAMI-V5.md)。

```bash
# 本机启动 V5 实时研发服务
bash scripts/run_hami_v5.sh --port 8766 --state results/hami_v5/runtime
```

打开 [V5 值班台](http://localhost:8766/) 后无需先设置算法参数。虚拟实时由独立后台持续推进，案例和 Blender 作业不会占用采样时钟。现场接入目前只接受带时间戳的只读汇总文件，缺少逐镜数据时系统会停止 APS 判定。

点开镜场右下角的 **地面 DNI**，可查看 16 个扇区与逐镜辐照、检索 KKS、对比最新采样与预测。虚拟实时模式可在图上选点设置云影。可直接查看 [云散前后对照](http://localhost:8766/#cases/B/112/dni/104)、[连续碎云](http://localhost:8766/#cases/SIM-BROKEN)、[常用工况及 AFD 曲线](http://localhost:8766/#cases) 和 [Blender 工程片](http://localhost:8766/#render/B)。

建议先在云散对照图中点击“变化最大 E2”，再切换“显示增减图”。两图会高亮同一批镜位，读数分别列出受遮镜数和其中在投数。右上角可导出 1080p PNG 和逐镜 CSV。回到案例，点选扇区名称可对照该区与全场的 DNI 曲线，再沿时间轴查看管屏热流、两路盐温和镜组动作。

数据口径、复现步骤和验收范围见 [V5 验收记录](docs/HAMI-V5-ACCEPTANCE.md)。地面 DNI 是气象模型值，模拟 AFD 和收益不作现场运行依据。

## 哈密一期智能镜场调度与吸热器数字孪生系统 V4.0

首页只提供 APS。选择工况后，静态镜单、逐镜 DNI、三维镜场、16 屏热流、双路盐温、滚动预测、离线回放与 Blender 成片共用一次运行的编号和场景摘要。**仅供内部研究。模拟限值与动作尚未经哈密厂方核准，系统没有设备下发通道。**

```bash
# 使用已准备的本机环境及 B00 基准，或先按 docs/HAMI-V4.md 安装离线包
bash scripts/run_hami_v4.sh gui --port 8765
```

进入 [控制台](http://localhost:8765/) 后先看“慢泵云散”。在第 75 秒打开研判详情，选择“在三维中追踪同一格”，在第 112 秒切换原方案与智能 APS。需要检查同一批镜子在五档等效盐量下能否通过时，进入“策略对比”中的步长与库存复核。内部交付目录为 `results/hami_v4/delivery/`。

命令行最小重算用 `bash scripts/run_hami_v4.sh run --case B`。联合筛选用 `--case G`，单日基准用 `bash scripts/run_hami_v4.sh day --day-buffer 2`。新计算均独立归档。E1 作为默认可调区，全场光斑与两条串联盐路都参加复核。

[查看 AFD 曲线](http://localhost:8765/?run=V4-20261219-001933-247ad2&view=afd) · [同工况六条预设](http://localhost:8765/?run=V4-20261219-001933-247ad2&view=batch&batch=BATCH-20261219-020943-8e7485) · [保留原镜单复核](http://localhost:8765/?run=V4-20261219-001933-247ad2&view=batch&batch=BATCH-20261219-020812-03014c)

还可以直接查看[分批撤回与恢复](http://localhost:8765/?run=V4P-20261219-030554-014e37&view=timing)、[12 面镜的连续改瞄](http://localhost:8765/?run=V4M-20261219-032740-ebf29a&view=slew)和[《回瞄途中》第 865 帧](http://localhost:8765/?run=V4M-20261219-032740-ebf29a&view=movie&clip=FILM-20261219-034632-f994e8&frame=865)。在影片内点“定位到三维”，核对仿真第 142.28125 秒的光斑与复核余量。

本机归档可直接打开[断网演示索引](results/hami_v4/delivery/demo/index.html)、[工程图册](results/hami_v4/delivery/Hami-APS-V4.pdf)和[试验记录](results/hami_v4/delivery/report.md)。完整解压 `Hami-APS-V4-demo.zip` 后打开 `index.html`，可断网回放 13 个代表事件和 12 个 AFD 对照。源码包附有 A、B、G、combined、T、M 及五档泵目标刷新周期，共 11 份参考归档。将 `Hami-APS-V4-studio` 解压到源码包旁边即可在安装后的控制台回看五组双版影片。其他直链需要完整研究库。交付文件保留在本地，未跟踪进 Git。

```bash
# 同一云散事件，先重新求解各自起点，再锁定 B 的镜单复核
bash scripts/run_hami_v4.sh batch --config cases/hami_v4/afd-sweep.json
bash scripts/run_hami_v4.sh batch --config cases/hami_v4/afd-fixed.json
```

## 哈密一期 APS V3

[选择 AFD 场景](http://localhost:8765/afd) · [本机验收报告](http://localhost:8765/afd/study/report.html) · [复算说明与文件索引](docs/HAMI-V3.md)

**模拟 AFD，仅用于研究，未经哈密厂方核准。** 静态和动态共用逐格限值、整镜复核及双盐路模型。支持六个一键方案、五档五种曲线、批量对比、温流敏感性和固定旧单压力测试。首屏默认 S3-P0，旧控制台保留原型回放。

```bash
bash scripts/run_hami_v3.sh minimal
bash scripts/run_hami_v3.sh gui --port 8765
```

完整试验用 `bash scripts/run_hami_v3.sh full --workers 4`。结果保存在 `results/hami_v3/`，打开 `report.html` 可跳转数据、图册和代表性回放。

## [历史原型与三维控制台](http://localhost:8765/classic)

此兼容入口仅由 `bash scripts/run_hami_v3.sh gui --port 8765` 提供。V4 独立服务的首页即新三维控制台，保留 `/afd` 研究入口。

产品只提供 APS。静态和动态共用哈密一期的镜位、吸热器几何、逐格允许能流密度（AFD）和两条交叉串联盐路。当前为研究仿真，输出供复核，未连接现场设备。

| 在 APS 中要做的事 | 操作 | 主要结果 |
| --- | --- | --- |
| 确定起始点 | 在“工况”选择北京时间、初始 DNI 和调度扇区。进入“静态瞄准”查看各屏 | 单工况的 16 组方位角和高度，居中对照、投入镜数、热流及出口盐温 |
| 追踪云影下的调度 | 进入“动态调度”，选择移动云影或突发云散 | 每 15 秒的选定扇区点位、全场投撤镜、逐屏盐温和周期峰值 |
| 复核调整效果 | 在同一时刻切换“固定起始点”和“动态 APS” | 同一云影和泵流量下的功率与热点差异 |
| 检查镜号和目标 | 点击右上角下载图标 | 当前帧逐镜 CSV，散焦镜目标留空 |
| 演示三维结果 | 旋转镜场，靠近吸热器或切换 Blender 镜头 | 实时画面与仿真帧同步。Blender 镜头仅在对应工况已渲染时可用 |

## 历史原型运行

在项目根目录使用 Python 3.10 或更新版本。已安装的环境可直接运行最后一行。

```bash
python -m venv .venv
.venv/bin/python -m pip install -e ".[gui]"
.venv/bin/cspaps gui
```

Windows 可执行 `.venv\Scripts\python.exe -m pip install -e ".[gui]"` 后双击 `Start-CSP-APS.cmd`。默认端口为 8765，可用 `--port` 指定其他端口。服务只监听本机。

首次使用源码项目时，程序从仓库上一级的 `APS2026.12.10进展` 目录读取项目坐标表，生成本地镜位和 KKS 对照表，再计算静态起点和动态回放。若坐标表位于其他位置，可先运行 `python scripts/adapt_hami.py --xlsx "坐标表路径"`。原始镜位、KKS 和仿真结果不随代码分发。使用离线文件时请按项目资料管理。

## 历史原型复算

```bash
cspaps aps cases/hami_phase1/case.yaml --time "2026-06-21 13:42" --dni 800
cspaps realtime cases/hami_phase1/case.yaml --time "2026-06-21 13:42" --dni 800 --panel E2
```

两条命令分别生成单工况结果和含静态起点的完整云影回放。输出位于 `results/hami_aps/runs/` 下独立的时间戳目录，完整回放包含 `Hami-APS.html`。控制台在“工况”中重新求解也会另存结果。离线 HTML 可以脱机查看和导出逐镜表。

默认 E2 案例在北京时间 13:42、初始 DNI 800 W/m² 下运行。选择“突发云散”后，时间轴停在 04:45，向前一步可看到云散后泵流量滞后带来的集中散焦。移动云影的 05:45 适合检查起始点与当前点的差异。查看某屏只切换观察对象，调度扇区在“工况”里更改。

**工程边界**　试算采用 14,500 面镜、16 个等角扇区、理想中心射线、有限光斑、暂定入射 AFD 1,000 kW/m² 和 5% 裕度。每条盐路的第 4 屏之后交叉换侧。正式 AFD、屏号角度、现场镜况、泵阀和投撤镜响应仍需核对。详见[模型、假设与下一步资料](docs/HAMI-PHASE1.md)。

## 项目资料

- [会议与工程资料的逐项对照](docs/HAMI-SOURCES.md)给出会议时间戳、原始文件和口径差异。
- [云散时的动作与延时复核](docs/HAMI-PHASE1.md#云散时调点和投撤镜各起什么作用)比较只调点、只投撤镜和两项联动的结果。
- [哈密仿真与 Blender 复现](docs/HAMI-PHASE1.md)列出安装说明、仿真脚本、双镜头视频和验证数据。
- 通用 APS 可用 `cspaps gui cases/aksai_demo.yaml` 加载另一个算例，提供单时刻优化、云影回放和光学校验。通用算例使用各自的假设，哈密一期联动热工计算使用本项目专用入口。
- 开发环境可执行 `python -m pip install -e ".[dev]"`。哈密测试使用 `python -m pytest -q tests/test_*hami*.py`。通用光学推导可查阅[模型记录](docs/MODEL.md)，旧版技术文档收在[研究存档](docs/README-0.9-archive.md)。
