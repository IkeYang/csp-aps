#!/usr/bin/env python3
"""Build a checked offline Hami V5 engineering and Blender delivery ZIP."""
from __future__ import annotations
import argparse, hashlib, json, shutil, tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile
from cspaps.hami_v4.spec import ROOT, read, write
from cspaps.hami_v5 import examples
from cspaps.hami_v5.studio import ASSETS
from cspaps.hami_v5.terrain import TERRAIN
V4=ROOT/"results/hami_v4"; V5=ROOT/"results/hami_v5"; OUT=V5/"delivery"
LESSONS=read(ROOT/"cases/hami_v5/lessons.json")
RUNS={x["run"] for x in LESSONS if x.get("run")}

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1048576),b""): h.update(chunk)
    return h.hexdigest()

def copy_file(source,dest):
    if not source.is_file(): raise FileNotFoundError(source)
    dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(source,dest)

def copy_tree(source,dest):
    if not source.is_dir(): raise FileNotFoundError(source)
    for path in sorted(source.rglob("*")):
        if not path.is_file() or path.is_symlink(): continue
        if any(x in {".git","__pycache__",".pytest_cache",".venv",".aps-v4",".aps-v5",".aps-blender"} for x in path.parts): continue
        if path.suffix in {".pyc",".pyo",".nbc",".nbi",".log"}: continue
        copy_file(path,dest/path.relative_to(source))

def checked_run(run,target):
    if run in examples.PREBUILT:
        source=examples.path(run)
        manifest=examples.manifest(run)
    else:
        source=V4/"runs"/run
        manifest=read(source/"manifest.json")
    if manifest["id"]!=run: raise ValueError("案例编号与封存清单不匹配 "+run)
    copy_file(source/"manifest.json",target/"manifest.json")
    for name,expected in manifest["files"].items():
        file=source/name
        if Path(name).name!=name or digest(file)!=expected: raise ValueError("案例摘要不匹配 "+run+"/"+name)
        copy_file(file,target/name)

def sample_build(stage, *, with_vendor=False):
    """Allowlist the distributable test fixture. Never traverse any run or local layout."""
    for path in (ROOT / "src/cspaps").rglob("*.py"):
        if not path.is_symlink() and path.is_file():
            copy_file(path, stage / path.relative_to(ROOT))
    for name in ("hami", "twin", "twin5"):
        for path in (ROOT/"src/cspaps/data"/name).iterdir():
            if path.suffix in {".js",".css",".svg",".html",".woff2"} and not path.is_symlink():
                copy_file(path, stage / path.relative_to(ROOT))
    for name in ("sample.yaml", "afd_presets.yaml", "scales.json", "terrain.json"):
        path = ROOT / "src/cspaps/data/twin5" / name
        copy_file(path, stage / path.relative_to(ROOT))
    # No directory-wide JSON/CSV glob here. An operator may have put a
    # workbook export or an unapproved local table next to a public template.
    fixtures = {
        "hami_v3": ("S3-P3.yaml", "afd_presets.yaml", "approved_table_template.csv", "profile_example.csv"),
        "hami_v4": ("afd-fixed.json","afd-sweep.json","custom-cloud.json","execution-ui.json","execution.json",
                    "film-paced.json","film-preview.json","film-slew.json","film.json","release.json"),
        "hami_v5": ("lessons.json", "reference.json"),
    }
    for family,names in fixtures.items():
        for filename in names:
            path = ROOT / "cases" / family / filename
            copy_file(path, stage / path.relative_to(ROOT))
    for name in ("cases/hami_phase1/case.yaml","tests/conftest.py","README.md","pyproject.toml",
                 "docs/HAMI-INPUTS.md","docs/HAMI-V3.md","docs/HAMI-V4.md","docs/HAMI-V5.md"):
        copy_file(ROOT/name,stage/name)
    for group in ("scripts","tests"):
        for file in (ROOT/group).glob("*hami*"):
            if file.suffix in {".py",".sh",".cjs"} and not file.is_symlink():
                copy_file(file,stage/group/file.name)
    if with_vendor:
        for name in ("linux-cp311","blender-cp311","gpu-cp311"):
            copy_file(V4/"delivery"/(name+".txt"),stage/"vendor"/(name+".txt"))
        for name in ("wheels","gpu-wheels","blender-wheels"):
            copy_tree(V4/"delivery"/name,stage/"vendor"/name)
    install = "bash scripts/install_hami_v5.sh" if with_vendor else 'python -m pip install -e ".[dev]"'
    (stage/"DELIVERY-NOTES.md").write_text(
        "# APS 合成功能样例 · 无工程档\n\n    sha256sum -c SHA256SUMS\n    "+install+
        "\n    bash scripts/run_hami_v5.sh --synthetic --port 8776 --state results/demo --start 10:45:00"
        "\n\nhttp://127.0.0.1:8776/  详见 docs/HAMI-INPUTS.md。仅限研究。"
        "\n\n离线依赖面向 Linux x86_64、Python 3.11，需有 venv、FFmpeg、ffprobe 和中文系统字体。"
        "镜表复核工具所需 openpyxl 和 DWG 读取工具另装。浏览器验收脚本另需 Node 和 Playwright。\n",encoding="utf-8")
    checks=[f"{digest(p)}  {p.relative_to(stage).as_posix()}" for p in sorted(stage.rglob("*")) if p.is_file()]
    (stage/"SHA256SUMS").write_text("\n".join(checks)+"\n",encoding="utf-8")
    write(stage/"delivery-manifest.json",dict(version="hami-fixture/1",dataset="synthetic",staging=False,
          files=len(checks),prebuiltRuns=[],renderJobs=[],runs=[],sha256=digest(stage/"SHA256SUMS"),
          vendor=with_vendor,safety="no field commands, synthetic input only"))


def build(stage, *, staging=False):
    for name in ("src/cspaps","cases/hami_phase1","cases/hami_v3","cases/hami_v4","cases/hami_v5"):
        copy_tree(ROOT/name,stage/name)
    for path in (ROOT/"scripts").glob("*hami*"):
        if path.suffix in {".py",".sh",".cjs"}: copy_file(path,stage/"scripts"/path.name)
    copy_file(ROOT/"tests/conftest.py",stage/"tests/conftest.py")
    for path in (ROOT/"tests").glob("*hami*.py"): copy_file(path,stage/"tests"/path.name)
    for path in (ROOT/"docs").glob("HAMI*.md"): copy_file(path,stage/"docs"/path.name)
    for name in ("README.md","pyproject.toml",".gitignore"): copy_file(ROOT/name,stage/name)
    # The high-resolution audit cells are a separate, read-only attachment.
    # Omit both when unavailable. Do not reconstruct them from the display grid.
    for asset in ("source.json", "B112.csv.gz"):
        check = V4 / "validation/receiver" / asset
        if check.is_file():
            copy_file(check, stage / check.relative_to(ROOT))
    copy_tree(ROOT/"results/hami_v3/B00-original",stage/"results/hami_v3/B00-original")
    copy_tree(ROOT/"results/hami_v3/cases/B00",stage/"results/hami_v3/cases/B00")
    copy_tree(ROOT/"results/hami_v3/static/B-S3-P0",stage/"results/hami_v3/static/B-S3-P0")
    copy_file(V4/"showcase.json",stage/"results/hami_v4/showcase.json")
    for run in sorted(RUNS.difference(examples.PREBUILT)):
        checked_run(run,stage/"results/hami_v4/runs"/run)
    for run in examples.PREBUILT:
        checked_run(run,stage/"results/hami_v5/prebuilt/examples/runs"/run)
    write(stage/"results/hami_v5/prebuilt/examples/summary.json",examples.catalog())
    copy_tree(examples.STUDY,stage/examples.STUDY.relative_to(ROOT))
    for day in ("DAY-20261219-010636-684dee","DAY-20261220-005315-efd21d"):
        copy_tree(V4/"days"/day,stage/"results/hami_v4/days"/day)
    vendor=V4/"delivery"
    for name in ("linux-cp311.txt","gpu-cp311.txt","blender-cp311.txt","wheels","gpu-wheels","blender-wheels"):
        src=vendor/name
        if src.is_dir(): copy_tree(src,stage/"vendor"/name)
        else: copy_file(src,stage/"vendor"/name)
    render_ids=("V5F-aabf76e1423a4b47","V5F-b5a068c63faa4abf",
                "V5F-568d082e76a0489e","V5F-36cc78cab330455e",
                "V5F-d402931a7515480a","V5F-510a209aac0a426f",
                "V5F-df41b1a092254505","V5F-818cd7f667ce468d")
    current={read(V5/"acceptance"/f"dni-{s}-film"/"decoded.json")["job"]:s for s in ("b","broken")}
    if not set(current).issubset(render_ids): raise ValueError("缺少本轮地面 DNI 影片")
    for job in render_ids:
        source=V5/"runtime/render-jobs"/job; status=read(source/"status.json")
        if status["state"]!="complete" or not status["files"]: raise ValueError("Blender 作业尚未完成 "+job)
        if status["id"]!=job: raise ValueError("Blender 归档编号不一致 "+job)
        if status["case"] in examples.IDS:
            run=status["case"]
            seal=examples.manifest(run)
        else:
            run=next(v["run"] for v in LESSONS if v["id"]==status["case"])
            seal=read(V4/"runs"/run/"manifest.json")
        if (status["sha"]!=seal["files"]["scene.json"] or status["run"]!=run or
                status["terrainSha"]!=digest(TERRAIN) or
                not set(status["files"])<=set(ASSETS)):
            raise ValueError("Blender 与镜场、地形或工程归档不匹配 "+job)
        if status["mode"]=="film":
            probe=read(V5/"runtime/render-jobs"/status["probe"]/"status.json")
            if status["probe"] not in render_ids or probe["settings"]!=status["settings"]:
                raise ValueError("渲染样帧配置与成片不匹配 "+job)
        if job in current:
            report=read(V5/"acceptance"/f"dni-{current[job]}-film"/"decoded.json")
            if (report["files"]!=status["files"] or not status.get("groundDni") or
                    report["clockRows"]!=status["frames"] or report["sample"]!=status["probe"]):
                raise ValueError("地面 DNI 逐帧复核未通过 "+job)
        dest=stage/"results/hami_v5/prebuilt/render-jobs"/job
        copy_file(source/"status.json",dest/"status.json")
        for asset,expected in status["files"].items():
            if (source/asset).is_symlink() or digest(source/asset)!=expected: raise ValueError("Blender 文件摘要不匹配 "+job+"/"+asset)
            copy_file(source/asset,dest/asset)
    sample="慢泵云散-104至112秒-逐镜DNI对照.csv"
    reports=read(V5/"acceptance/dni-exports.json")
    if not reports["passed"] or len(reports["files"])!=6:
        raise ValueError("地面 DNI 图像复核尚未完成")
    assets={name:v["sha256"] for name,v in reports["files"].items()}
    passage=read(V5/"acceptance/dni-passage.json")
    valid=read(V5/"acceptance/dni-valid-time.json")
    if (passage["forecastId"]!=valid["forecastId"] or passage["plottedSeconds"]!=181 or
            [r["offset"] for r in passage["frames"]]!=[0,30,60,120,180] or passage["file"] in assets):
        raise ValueError("地面 DNI 云影移动图与预测记录不一致")
    assets[passage["file"]]=passage["sha256"]
    for name,expected in {**assets,sample:reports["tableSha256"]}.items():
        if (Path(name).name!=name or (name!=sample and not name.endswith(".png")) or
                (OUT/name).is_symlink() or digest(OUT/name)!=expected):
            raise ValueError("地面 DNI 图表与复核记录不一致 "+name)
        copy_file(OUT/name,stage/"examples"/name)
    original=Path("/mnt/data/YLX/APS/哈密一期-只读接入联调包.zip")
    if original.is_file(): copy_file(original,stage/"reference/用户提供的只读接入联调包.zip")
    required=["dni-acceptance.json","dni-clock.json","dni-ui.json","dni-csv.json","dni-cloud.json",
              "dni-exports.json","dni-export-times.json","dni-valid-time.json","dni-valid-weather.json",
              "dni-valid-status.json","dni-valid-clock.json","dni-transition-weather.json",
              "dni-transition.json","dni-cpu-latency.json","dni-valid-time-cpu4.json",
              "dni-valid-weather-cpu4.json","dni-cpu4-comparison.json","dni-passage.json",
              "dni-passage-observations.json",
              "dni-recording.json","dni-recorded-film.json","pytest-dni-project.xml","pytest-dni.xml",
              "dni-b-probe/summary.json","dni-b-film/summary.json","dni-b-film/decoded.json",
              "dni-broken-probe/summary.json","dni-broken-film/summary.json","dni-broken-film/decoded.json"]
    if not staging:
        required.extend(["soak-dni/summary.json","soak-dni/samples.jsonl","soak-dni/clock-audit.json",
                         "offline-dni/summary.json","offline-dni/acceptance.json","offline-dni/feed.json",
                         "offline-dni/pytest.xml","offline-dni/app-clock.json","offline-dni/sunrise-clock.json",
                         "offline-dni/soak/summary.json","offline-dni/media.json","offline-dni/b-decoded.json",
                         "offline-dni/broken-decoded.json","offline-dni/candidate.json",
                         "offline-dni/candidate-api.json","offline-dni/candidate-exports.json",
                         "offline-dni/candidate-tests.xml","offline-dni/candidate-media.json",
                         "offline-dni/candidate-static.json","offline-dni/candidate-soak/summary.json",
                         "offline-dni/browser/summary.json","offline-dni/browser/clock.json",
                         "offline-dni/browser/paired.png","offline-dni/browser/overlay.png",
                         "offline-dni/browser/resumed-forecast.png","offline-dni/browser/after-midnight.png",
                         "offline-dni/desktop/summary.json","offline-dni/desktop/live.png",
                         "offline-dni/desktop/lookahead.png","offline-dni/desktop/playback.png",
                         "offline-dni/desktop/lookahead-change.png","offline-dni/desktop/history.png"])
        soak=read(V5/"acceptance/soak-dni/summary.json")
        audit=read(V5/"acceptance/soak-dni/clock-audit.json")["runtime"]
        if (not soak["passed"] or soak["elapsed"]<7199 or soak["polls"]<481 or
                soak["sessions"]!=[audit["session"]] or audit["gaps"] or
                audit["samples"]!=soak["sampleGain"]+1 or audit["missingSeconds"] or
                soak["dni"]["offsets"]!=[0,30,60,120,180] or soak["dni"]["current"]!=soak["polls"]):
            raise ValueError("DNI 连续监视检查未通过")
    for rel in required:
        src=V5/"acceptance"/rel
        if rel.endswith(".xml"):
            suite=ET.parse(src).find("testsuite")
            if suite is None or int(suite.get("tests",0))<1 or int(suite.get("errors")) or int(suite.get("failures")):
                raise ValueError("测试报告不完整或有失败项 "+rel)
        if rel.endswith(".json") and read(src).get("passed",True) is not True:
            raise ValueError("验收报告未通过 "+rel)
    for rel in required:
        copy_file(V5/"acceptance"/rel,stage/"evidence"/rel)
    for rel in ("case-cell-audit.json","continuity-browser.json","feed-integration.json","day-switch.json",
                "numerics-release.json","release-browser/summary.json","product-final/summary.json",
                "product-final/case-dense-cell-112s.png","studio-v5-probe/summary.json",
                "studio-v5-film/summary.json","studio-pause-proof/film/summary.json",
                "pytest-final.xml","feed-final/summary.json",
                "dni-render/summary.json","dni-film/summary.json",
                "soak-v5-clean/summary.json","soak-v5-clean/samples.jsonl",
                "soak-v5-clean/clock-audit.json"):
        file=V5/"acceptance"/rel
        if file.is_file(): copy_file(file,stage/"evidence"/rel)
    note="""# 哈密一期 V5 工程交付包

Linux x86_64 与 CPython 3.11。系统需提供 FFmpeg、ffprobe、中文字体。使用显卡时需安装兼容的 NVIDIA/CUDA 驱动。

    sha256sum -c SHA256SUMS
    bash scripts/install_hami_v5.sh
    bash scripts/run_hami_v5.sh --port 8766 --state results/hami_v5/runtime

打开 http://localhost:8766/。本包含工程坐标、KKS、封存算例及模型参数，仅限授权内部环境，无设备控制接口。

APS 提供单日静态计划、滚动热工预测及动态调度。没有年度计算。现场入口是只读汇总，资料不足时不做逐格判定。

运行监视、预测预演与三维案例共享地面 DNI 分布。点开镜场右下角的小地图查看扇区、逐镜辐照与遮挡。案例中心提供天气与泵、模拟 AFD 两组常用工况。六秒早散案例根据原灵敏度试验单独复算。

可直接打开 http://localhost:8766/#cases/B/112/dni/104 对照慢泵云散的 104 秒与 112 秒。点击“变化最大 E2”可高亮两图的同一扇区，再点“显示增减图”区分减弱和增强区域。图像按钮可保存 1080p PNG，下载按钮导出逐镜 CSV。examples 目录内有六张浏览器导出图、一张东移云五时刻预测与逐秒曲线图和 14,500 行逐镜记录。工程口径与复核边界见 docs/HAMI-V5.md 和 docs/HAMI-V5-ACCEPTANCE.md。

AFD、5%预留、泵响应和两路串联屏序未经电站或设计方核准。视频及收益仅代表模拟工况，不能用于运行控制或现场报警设定。

Blender 附有慢泵云散 1080p、连续碎云 720p 双版本成片和代表性样帧。两段新版工程片均显示同帧地面 DNI、16 屏 FD 和最小复核余量。旧版样帧及影片保留供核对。只读联调包为用户提供的产品资料，当前未接入电站设备。
"""
    (stage/"DELIVERY-NOTES.md").write_text(note,encoding="utf-8")
    checks=[]
    for file in sorted(p for p in stage.rglob("*") if p.is_file() and p.name!="SHA256SUMS"):
        checks.append(f"{digest(file)}  {file.relative_to(stage).as_posix()}")
    (stage/"SHA256SUMS").write_text("\n".join(checks)+"\n",encoding="utf-8")
    write(stage/"delivery-manifest.json",dict(version="Hami APS V5.0",staging=staging,files=len(checks),runs=sorted(RUNS),
        prebuiltRuns=list(examples.PREBUILT),
        renderJobs=list(render_ids),sha256=hashlib.sha256((stage/"SHA256SUMS").read_bytes()).hexdigest(),
        target="Linux x86_64 / CPython 3.11",safety="read-only field integration; no device command output"))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=OUT/"Hami-APS-V5-engineering.zip")
    ap.add_argument("--staging",action="store_true",help="在完整验收前为隔离安装检查创建临时包")
    ap.add_argument("--sample",action="store_true",help="只打包合成样例与测试")
    ap.add_argument("--with-vendor",action="store_true",help="为合成样例加入本机已有的授权离线依赖")
    args=ap.parse_args(); args.out.parent.mkdir(parents=True,exist_ok=True)
    if args.with_vendor and not args.sample:
        ap.error("--with-vendor 仅用于 --sample")
    if args.sample and (args.staging or args.out.exists() or args.out.resolve()==(OUT/"Hami-APS-V5-engineering.zip").resolve()):
        ap.error("合成包须指定新的独立 --out 路径且不可混合 --staging")
    if args.staging and args.out.resolve()==(OUT/"Hami-APS-V5-engineering.zip").resolve():
        ap.error("临时包须指定独立 --out 路径")
    with tempfile.TemporaryDirectory(prefix="hami-v5-delivery-",dir=args.out.parent) as temp:
        stage=Path(temp)/"Hami-APS-V5"; stage.mkdir()
        if args.sample: sample_build(stage,with_vendor=args.with_vendor)
        else: build(stage,staging=args.staging)
        tmp=args.out.with_suffix(args.out.suffix+".partial"); tmp.unlink(missing_ok=True)
        with ZipFile(tmp,"w",allowZip64=True,compresslevel=5) as archive:
            for file in sorted(p for p in stage.rglob("*") if p.is_file()):
                method=ZIP_STORED if file.suffix in {".whl",".zip",".mp4",".blend",".png",".jpg",".npz"} else ZIP_DEFLATED
                archive.write(file,Path("Hami-APS-V5")/file.relative_to(stage),compress_type=method)
        tmp.replace(args.out)
    print(json.dumps(dict(file=str(args.out),bytes=args.out.stat().st_size,sha256=digest(args.out)),ensure_ascii=False))

if __name__=="__main__": main()

