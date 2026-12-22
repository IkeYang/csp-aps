"""Assemble internal and presentation bundles from the pinned Hami release without modifying a source run."""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from cspaps.hami_v4.archive import standalone
from cspaps.hami_v4.refine import reviewed
from cspaps.hami_v4.resources import ensure_capacity, limit
from cspaps.hami_v4.spec import NOTE, OUT, ROOT, VERSION, read, source_hash, write

KITS = ("source", "render", "demo", "studio", "show")
DST = OUT / "delivery"
V3 = ROOT / "results" / "hami_v3"
SPEC = read(ROOT / "cases/hami_v4/release.json")
VALID = OUT / "validation"


def checksum(file):
    with open(file, "rb") as f:
        return (
            hashlib.file_digest(f, "sha256").hexdigest()
            if hasattr(hashlib, "file_digest")
            else chunk_hash(f)
        )


def chunk_hash(f):
    h = hashlib.sha256()
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
        h.update(chunk)
    return h.hexdigest()


def need(condition, message):
    if not condition:
        raise ValueError(message)


def paths(root):
    return [
        p
        for p in sorted(root.rglob("*"))
        if p.is_file()
        and not p.is_symlink()
        and not any(
            seg
            in {"__pycache__", ".git", ".DS_Store", ".pytest_cache", ".venv", ".aps-v4", ".aps-blender"}
            for seg in p.parts
        )
        and p.suffix not in {".nbc", ".nbi", ".pyc", ".pyo", ".bak", ".log"}
    ]


def copy(p, q):
    q.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p, q)


def filetree(p, q):
    need(p.is_dir(), f"Missing directory {p}")
    for child in paths(p):
        copy(child, q / child.relative_to(p))


def table(path, rows):
    data = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(k for row in data for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(data)


def pin():
    data = read(OUT / "showcase.json")
    need(data == read(OUT / "audits" / SPEC["audit"] / "index.json"), "验收试验编号已变化")
    data.update(read(OUT / "expanded.json"))
    need(read(OUT / "sampler.json") == SPEC["sampler"], "泵刷新试验清单错配")
    data.update(SPEC["sampler"])
    data.update(SPEC["timed"])
    return data


def run_meta(key, idx):
    root = OUT / "runs" / idx[key]
    meta = read(root / "manifest.json")
    need(meta["id"] == idx[key] and meta["version"] == VERSION and meta["origin"] == "V4", key)
    for name, val in meta["files"].items():
        need(Path(name).name == name and checksum(root / name) == val, f"{key}/{name}")
    return root, meta


def make_source(base):
    for name in ("src/cspaps", "cases/hami_phase1", "cases/hami_v3", "cases/hami_v4"):
        filetree(ROOT / name, base / name)
    for p in (ROOT / "scripts").glob("*hami*"):
        if p.suffix in {".sh", ".py", ".cjs"}:
            copy(p, base / "scripts" / p.name)
    for p in (ROOT / "tests").glob("test*hami*.py"):
        copy(p, base / "tests" / p.name)
    for p in (ROOT / "docs").glob("HAMI*.md"):
        copy(p, base / "docs" / p.name)
    for name in ("pyproject.toml", "README.md", ".gitignore", "LICENSE", "LICENSE.md", "docs/MODEL.md"):
        if (ROOT / name).is_file():
            copy(ROOT / name, base / name)
    for name in ["B00-original", "cases/B00/cases/hami_phase1"]:
        filetree(V3 / name, base / "results" / "hami_v3" / name)
    # Include the sealed, same-machine reference runs to permit direct visual playback,
    # even before the first expensive fresh solve. No old static solver caches.
    idx = pin()
    ref = base / "results/hami_v4"
    aset = {k: idx[k] for k in ("A", "B", "G", "combined", "T", "M", *SPEC["sampler"])}
    for k, id_ in aset.items():
        src, m = run_meta(k, idx)
        for fname in ["manifest.json", *m["files"]]:
            copy(src / fname, ref / "runs" / id_ / fname)
        need(reviewed(m) is not None, f"{k} 缺少加密复核")
        for fname in ("result.json", "samples.csv"):
            copy(OUT / "refinements" / id_ / fname, ref / "refinements" / id_ / fname)
    # Retain the parent evidence of both derived replays. Copy sealed trials,
    # excluding unrelated, unpinned user submissions made after the study.
    for case in ("G", "B", "combined"):
        check = read(VALID / "execution" / case / "checked.json")
        pace = read(VALID / "paced" / case / "checked.json")
        need(check["run"] == pace["run"] == idx[case], "动作与主事件错配")
        for trial in check["trials"].values():
            rel = Path("execution") / idx[case] / trial
            filetree(OUT / rel, ref / rel)
        for parent in pace["trials"].values():
            rel = Path("pacing") / idx[case] / parent["trial"] / parent["pace"]
            filetree(OUT / rel, ref / rel)
    write(ref / "showcase.json", aset)
    write(ref / "sampler.json", SPEC["sampler"])
    for doc in ("linux-cp311.txt", "wheels"):
        f = DST / doc
        (filetree if f.is_dir() else copy)(f, base / "vendor" / doc)
    for fname in ("project-tests.log", "v4.log", "browser.json"):
        copy(VALID / fname, base / "evidence" / fname)
    write(
        base / "manifest.json",
        dict(
            version=VERSION,
            base=SPEC["reference"],
            packaged_source=source_hash(),
            archived=aset,
            notice=NOTE,
            interpreter="CPython 3.11 / Linux x86_64",
            study="内部研发镜位及 KKS，仅限授权人员使用",
        ),
    )
    (base / "START.txt").write_text(
        """哈密一期 APS 4.0  /  内部离线复算

1  解压后进入本目录，使用 Linux x86_64、CPython 3.11 和 venv。
2  在首次安装前运行 sha256sum -c SHA256SUMS。源码及依赖均在本目录。
3  bash scripts/install_hami_v4.sh
4  bash scripts/run_hami_v4.sh gui --port 8765
5  浏览器打开 http://localhost:8765/ ，默认显示 B 的第 75 秒。
6  命令行重算用 bash scripts/run_hami_v4.sh run --case B 或 --case G。
7  首次安装的空输出复算可设置 HAMI_V4_OUT="$PWD/results/repeat"。
8  PYTHONPATH=$PWD/src .aps-v4/bin/python -m pytest -q tests/test_hami_v4.py

本包带 A、B、G、combined、五档刷新周期、T 分批和 M 轨迹的 11 份归档。其他工况可重新计算。
可选的 Hami-APS-V4-studio 同级解压即可配对成片，无需安装 Blender 即可在控制台回看。
V3 完整历史归档、项目级开发依赖及中间帧不随本包分发。
渲染环境请另解压 Hami-APS-V4-render.zip 并查阅 docs/HAMI-V4.md。
本包含工程坐标、KKS 和模拟输入，仅限内部研究。无设备下发通道。
模拟 AFD 未经哈密厂方核准。
""",
        encoding="utf8",
    )


def make_render(base):
    for p in ["blender-cp311.txt", "gpu-cp311.txt", "blender-wheels", "gpu-wheels"]:
        f = DST / p
        (filetree if f.is_dir() else copy)(f, base / p)
    (base / "START.txt").write_text(
        """Blender 离线渲染依赖  /  Linux x86_64  ·  CPython 3.11

请将本文件夹解压在 Hami-APS-V4-source 同一级目录。进入源码包目录运行
bash scripts/install_hami_v4.sh --render --gpu
无 CUDA 12 环境时省略 --gpu。CuPy 仅用于按空闲显存筛选渲染设备。
主环境和 Blender 环境分别安装。系统须提供 FFmpeg / ffprobe、Noto CJK 和 DejaVu Sans Mono 字体。
各软件包与许可见对应轮包 dist-info。版本和使用方式见主工程 docs/HAMI-V4.md。
""",
        encoding="utf8",
    )


def make_studio(base, public):
    idx = pin()
    clips = {}
    for key in SPEC["films"]:
        source, meta = run_meta(key, idx)
        folder = OUT / "films" / idx[key] / SPEC["films"][key]
        status = read(folder / "status.json")
        need(
            status["status"] == "完成"
            and status["sha"] == meta["files"]["scene.json"]
            and status["run"] == meta["id"],
            key,
        )
        for file, sha in status["files"].items():
            need(checksum(folder / file) == sha, "影片摘要不一致 " + file)
        dest = base / key
        if public:
            copy(
                folder / "show.mp4",
                base
                / {
                    "A": "01-镜场掠影.mp4",
                    "B": "02-云散之前.mp4",
                    "G": "03-重返晴空.mp4",
                    "T": "04-分秒之间.mp4",
                    "M": "05-回瞄途中.mp4",
                }[key],
            )
            continue
        need(checksum(folder / "clock.json") == status["clock_sha256"], "时钟摘要不一致")
        clips[meta["id"]] = dict(
            name=key, film=status["id"], status_sha256=checksum(folder / "status.json")
        )
        for name in [
            *status["files"],
            "status.json",
            "task.json",
            "clock.json",
            "score.wav",
            "probe.json",
            "resources.json",
        ]:
            copy(folder / name, dest / name)
        task = read(folder / "task.json")
        write(
            dest / "render-settings.json",
            {k: v for k, v in task.items() if k not in ("root", "binder", "id", "sha")},
        )
        table(dest / "clock-numeric.csv", read(dest / "clock.json"))
        for name in ("input.json", "manifest.json", "actions.csv", "timeline.csv", "scene.json.gz"):
            copy(source / name, dest / "data" / name)
        if key == "M":
            for item in ("motion.csv", "sweep.csv"):
                copy(source / item, dest / "data" / item)
        table(dest / "data" / "reviewed.csv", reviewed(meta)["outcomes"])
        copy(VALID / "films" / (key + ".json"), dest / "validation.json")
    if not public:
        write(base / "studio.json", dict(version=VERSION, notice=NOTE, runs=clips))
    text = (
        """哈密一期 APS · 镜场动态展示

01 镜场掠影    15 s  720p
02 云散之前    60 s  1080p
03 重返晴空    60 s  1080p
04 分秒之间    48 s  1080p
05 回瞄途中    48 s  1080p

影片按模拟事件生成，镜面、地形、光路和云层有示意处理。未采用实测运行记录。
未经厂方核准。已移除逐镜文件和调度指标，画面仍含可辨认的场地布局，外发请先取得授权。
"""
        if public
        else """哈密一期 APS · 内部 Blender 工程
A 恒流，B 名义库存，G 联合库存，T 分批调度，M 连续改瞄采样。工程片 engineering.mp4 与展示片 show.mp4 取自同一次计算和渲染。
将本目录解压在 Hami-APS-V4-source 旁边。安装后的源码包会从此目录只读加载同一运行的影片。
原始 task.json 仅为归档，含生成机目录，重建使用 render-settings.json。
用 Blender 4.5 打开 editable.blend。热图、镜位、云影和原始帧时钟已保存在工程内。
clock.json 是数值时钟。clock-numeric.csv 由该时钟导出。早期帧表 frames.csv 的机位列有 NumPy 类型标记，仅留作溯源。
分屏对照在主时间轴后另放参考帧。配乐在 score.wav，字幕、仪表和分屏由 Python 合成。
data 中保存对应仿真摘要、指令与压缩场景。重建时使用源码包中同一编号的归档及各目录的 render-settings.json。
模拟 AFD 未经厂方核准。包含内部工程信息，未经授权不得对外提供。
"""
    )
    (base / "START.txt").write_text(text, encoding="utf8")


def make_demo(base):
    from report_hami_v4 import demo_index

    from cspaps.hami_v4.batch import load_batch

    idx = pin()
    outcomes = []
    for key in SPEC["showcase"]:
        src, meta = run_meta(key, idx)
        dest = base / "events" / key
        dest.mkdir(exist_ok=True, parents=True)
        (dest / "replay.html").write_text(standalone(src), encoding="utf-8")
        for fname in (
            "input.json",
            "manifest.json",
            "actions.csv",
            "mirrors.csv",
            "comparison.csv",
            "timeline.csv",
            "decisions.csv",
            "candidates.csv",
            "motion.csv",
            "sweep.csv",
            "inventory.csv",
        ):
            if fname in meta["files"] or fname == "manifest.json":
                copy(src / fname, dest / fname)
        review = reviewed(meta)
        need(review is not None, f"{key} 缺少加密复核")
        table(dest / "reviewed.csv", review["outcomes"])
        for row in review["outcomes"]:
            outcomes.append(dict(case=key, **row))
        refpath = OUT / "refinements" / meta["id"]
        for name in ("samples.csv", "result.json"):
            copy(refpath / name, dest / name)
    table(base / "outcomes.csv", outcomes)
    # Directly playable, independently sealed pressure tests and re-solves.
    # Each entry carries the original start, even for an infeasible mask.
    for mode in ("fixed", "sweep"):
        study = load_batch(SPEC["batches"][mode])
        need(study["complete"] and len(study["rows"]) == 6, "缺少 AFD 对照批次")
        for row in study["rows"]:
            key = row["scenario"]
            need(
                row["status"] == "reviewed"
                and key in ("S3-P0", "S1-P3", "S2-P3", "S3-P3", "S4-P3", "S5-P3"),
                key,
            )
            src, meta = run_meta(key, {key: row["run_id"]})
            rev = reviewed(meta)
            need(
                meta["files"]["scene.json"] == row["scene_sha"] and rev["seal"] == row["refinement_seal"],
                key + " 复核版本",
            )
            dest = base / "afd" / mode / key
            dest.mkdir(exist_ok=True, parents=True)
            (dest / "replay.html").write_text(standalone(src), encoding="utf-8")
            for name in (
                "manifest.json",
                "input.json",
                "actions.csv",
                "mirrors.csv",
                "timeline.csv",
                "comparison.csv",
            ):
                copy(src / name, dest / name)
            for name in ("samples.csv", "result.json"):
                copy(OUT / "refinements" / row["run_id"] / name, dest / name)
            table(dest / "reviewed.csv", rev["outcomes"])
    for k in ("F-age", "F-timeout", "F-domain"):
        copy(OUT / "runs" / idx[k] / "failure.json", base / "events" / k / "failure.json")
    for name in ("base", "buffer"):
        loc = OUT / "days" / SPEC["days"][name]
        copy(loc / "schedule.zip", base / "days" / (name + "-schedule.zip"))
        for item in ["dense_30.csv", "dense_30.json"]:
            copy(VALID / "dense" / loc.name / item, base / "days" / name / item)
    for suffix in ("json", "csv"):
        copy(VALID / "dense" / ("paired." + suffix), base / "days" / ("paired." + suffix))
    for src, name in [
        (OUT / "audits" / SPEC["audit"], "audit"),
        (OUT / "sensitivity" / SPEC["sensitivity"], "sensitivity"),
        (OUT / "scope" / SPEC["scope"], "scope"),
        (VALID / "independent", "independent"),
        (VALID / "prefix", "prefix"),
        (VALID / "receiver", "receiver"),
        (VALID / "substeps", "substeps"),
        (VALID / "afd-batch", "afd-batch"),
        (VALID / "install", "install"),
        (VALID / "legacy", "legacy"),
        (VALID / "execution", "execution"),
        (VALID / "paced", "paced"),
        (VALID / "sampler", "sampler"),
    ]:
        filetree(src, base / "evidence" / name)
    motion = VALID / "slew" / idx["M"]
    for fname in (
        "checked.json",
        "members.csv",
        "delay.csv",
        "direct.csv",
        "witness.csv",
        "browser/motion.png",
        "browser/cell.png",
        "browser/results.json",
    ):
        copy(motion / fname, base / "evidence" / "slew" / fname)
    for name in (
        "browser.json",
        "project-tests.log",
        "project-junit.xml",
        "v4.log",
        "v4.xml",
        "event-report.html",
        "hotspot.json",
        "report-layout.json",
    ):
        copy(VALID / name, base / "evidence" / name)
    for key in SPEC["films"]:
        copy(VALID / "films" / (key + ".json"), base / "evidence" / "films" / key / "decoded.json")
        copy(VALID / f"film-ui-{key}.json", base / "evidence" / "films" / key / "browser.json")
        src = OUT / "films" / idx[key] / SPEC["films"][key]
        for name in ("status.json", "blender_check.json", "probe.json", "storyboard.jpg"):
            copy(src / name, base / "evidence" / "films" / key / name)
    for item in (
        "formula_checks.csv",
        "sector_crosswalk.csv",
        "baseline_stages.csv",
        "circuits.csv",
        "rated_heat.csv",
        "delay_windows.csv",
        "moving_perturbations.csv",
        "physical_limits_pending.csv",
        "time_convergence.csv",
        "event_summary.csv",
        "dual_check.csv",
        "small_mip.csv",
        "profile_five_points.csv",
        "optical_closure.csv",
        "static_compare.csv",
        "baseline.csv",
        "mirror_power_delta.csv",
        "afd_comparison.csv",
        "afd_scenarios.csv",
        "afd_profiles.csv",
        "assumptions.csv",
        "power_matrix.csv",
        "figures/Hami-APS-V3.pdf",
        "afd_presets.yaml",
    ):
        copy(V3 / item, base / "evidence" / "V3" / item)
    for name in ("report.html", "report.md", "Hami-APS-V4.pdf", "release.json", "reviewed.csv"):
        copy(DST / name, base / name)
    demo_index(base, idx)
    (base / "START.txt").write_text(
        """哈密一期 APS 4.0 · 内部演示
请先完整解压本目录，用新版 Chrome / Edge 打开 index.html。
所有场景均可断网回放。原步长汇总 comparison.csv 保留原始状态，加密判定与收益请使用 reviewed.csv。
同目录内 events 为 13 个代表工况的曲线、KKS、逐镜与调度表。afd 是六条预设各自的固定镜单复核和重算，共 12 个回放。
evidence 保存复核、测试记录与 V3 对照。AFD 跨档位仅用于观察假设变化的影响。
days 含两套日计划、每时刻逐镜清单和配对能量积分。影片、源码及渲染环境独立交付。
内含工程数据和调度依据。仅供内部研究。模拟限值与执行未经厂方核准。
""",
        encoding="utf8",
    )


def verify_zip(file):
    with ZipFile(file) as z:
        names = z.namelist()
        need(len(set(names)) == len(names), "Duplicate path")
        for name in names:
            need(
                name.startswith(file.stem + "/") and ".." not in name.split("/") and "\\" not in name,
                name,
            )
        code = z.read(file.stem + "/SHA256SUMS").decode("utf8").splitlines()
        signatures = {file.stem + "/" + p: v for v, p in [s.split("  ", 1) for s in code]}
        need(set(signatures) == set(names) - {file.stem + "/SHA256SUMS"}, "Checksum coverage")
        for path, sha in signatures.items():
            with z.open(path) as f:
                need(chunk_hash(f) == sha, path)
    return dict(
        name=file.name,
        sha256=checksum(file),
        bytes=file.stat().st_size,
        files=len(names),
        checked=len(code),
    )


def build(kind):
    DST.mkdir(parents=True, exist_ok=True)
    ensure_capacity(DST, 3)
    name = "Hami-APS-V4-" + kind
    with TemporaryDirectory(dir=DST) as temp:
        base = Path(temp) / name
        base.mkdir()
        if kind == "studio" or kind == "show":
            make_studio(base, kind == "show")
        else:
            dict(source=make_source, render=make_render, demo=make_demo)[kind](base)
        files = sorted(p for p in base.rglob("*") if p.is_file())
        sums = base / "SHA256SUMS"
        sums.write_text(
            "".join(f"{checksum(p)}  {p.relative_to(base).as_posix()}\n" for p in files), encoding="utf8"
        )
        target = base.with_suffix(".zip")
        with ZipFile(target, "w", compression=ZIP_DEFLATED, compresslevel=5, allowZip64=True) as z:
            for p in [*files, sums]:
                method = (
                    ZIP_STORED
                    if p.suffix
                    in (".whl", ".mp4", ".npz", ".zip", ".pdf", ".gz", ".png", ".jpg", ".blend")
                    else ZIP_DEFLATED
                )
                z.write(p, p.relative_to(base.parent).as_posix(), compress_type=method)
        result = verify_zip(target)
        digest_file = DST / (name + ".sha256")
        digest_file.write_text(result["sha256"] + "  " + target.name + "\n", encoding="ascii")
        os.replace(target, DST / target.name)
        write(VALID / "bundles" / (kind + ".json"), result)
        if kind == "demo":
            # Use atomic file replacement to keep already opened demonstrations readable.
            for path in [*files, sums]:
                dest = DST / "demo" / path.relative_to(base)
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.replace(path, dest)
        print(result, flush=True)
    return result


def main():
    limit()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kits", choices=KITS, nargs="+")
    args = parser.parse_args()
    for kit in args.kits:
        build(kit)
    all_files = sorted(
        [
            *DST.glob("Hami-APS-V4-*.zip"),
            *DST.glob("Hami-APS-V4.pdf"),
            *DST.glob("report.*"),
            *DST.glob("release.json"),
            *DST.glob("reviewed.csv"),
        ]
    )
    (DST / "SHA256SUMS").write_text(
        "".join(f"{checksum(f)}  {f.name}\n" for f in all_files), encoding="utf8"
    )


if __name__ == "__main__":
    main()
