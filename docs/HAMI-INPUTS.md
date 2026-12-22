# 哈密一期输入与本地复现

## 从干净检出启动

在 Python 3.10–3.12 的独立环境中安装 `python -m pip install -e ".[dev]"`。执行下列命令，打开 http://127.0.0.1:8776/ 。只监听本机。

```bash
python -m cspaps.hami_v5 --synthetic --state results/hami-demo --port 8776 --start 10:45:00
```

首次启动先生成固定种子 621508 的 160 面随机测试场、16 个扇区、三张日计划以及慢泵与提前散云两组归档。编号以 DEMO 开头，低容量曲线只为构造可复现边界。真实写入日计划、场景与摘要后重读，失败即停止。损坏时保留原目录定位原因，使用新的 `--state` 重新生成。未显式使用 `--synthetic` 时绝不替换本机工程档。普通 wheel 支持合成计算和浏览器，独立 Blender 工具须使用含 scripts 的源码或离线包。

## 授权数据与顺序

1. 原始坐标工作簿、控制箱与立柱 KKS、布局 CAD、设计参数与流程图、竣工和当日状态由项目方在本地受控提供。不得上传、纳入公共代码或用图像补点。原始资料缺项须保留差异清单。工作簿额外读取依赖 `pip install -e ".[survey]"`。
2. 先读 `python scripts/adapt_hami.py --help` 和 `python scripts/audit_hami_layout.py --help`，在新的独立目录生成和交叉核查 layout.csv、kks_map.csv、坐标参考、投影北、端板偏移、图纸和异常项。不要覆盖已用镜表。同一镜号的转心 z 已包含高度。候选布置、当日可用、当前在投须分别确认。
3. 在本地按 [V3](HAMI-V3.md) 与 [V4](HAMI-V4.md) 生成 B00、静态镜单、日计划和回放，或装入已合法取得的同版封存包。V5 读取 `results/hami_v3/cases/B00/cases/hami_phase1/{case.yaml,layout.csv,kks_map.csv}`、`results/hami_v3/B00-original`、`results/hami_v4/days/<编号>/{schedule.zip,schedule.sha.json}`，启动可指定 `--day`。每个 `results/hami_v4/runs/<编号>` 须有 manifest.json 及其索引的同版场景。扩展示例在 `results/hami_v5/prebuilt/examples/runs`。仅有 lessons.json 和 reference.json 只能阅读历史讲解，不能复算封存值。保留旧档，重算使用不同编号。厂方 AFD、签发验证器、测量与设备时延缺失时，结论限于研发。
4. 只读输入格式见 [V5](HAMI-V5.md)，独立于仿真。没有逐镜状态不做逐格判断，不提供真实设备指令。断流恢复需要新采样与新预测。
5. 无私有文件执行 `python -m pytest -q --hami-data=sample`。完整包执行 `python -m pytest -q --hami-data=full`，缺必需档案会在收集前报错。只在明确合成模式或检测到完全无工程数据时跳过标有 hami_archive 的实物指纹检查。源码测试与内部集成验收分开记录。

## 离线复现

`python scripts/package_hami_v5.py --sample --out results/hami-sample.zip` 只收录源代码、样例定义、界面和回归测试。可在本机已有合法 Linux CPython 3.11 离线依赖时添加 `--with-vendor`，随后运行 `python scripts/check_hami_v5_zip.py results/hami-sample.zip`。依赖和工程资产不得擅自外发。包内先校验 SHA256SUMS 再安装。图表用系统中文字体，离线录像需 ffmpeg、ffprobe、中文字体和 Blender Python。无原始归档时禁止伪造历史签名。
