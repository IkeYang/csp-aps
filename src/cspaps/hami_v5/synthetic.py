"""Opt-in, non-site V5 dataset. Build only below a fresh demo directory.

Run this module in a child process before importing the V3/V4 data modules.
Original sites and sealed scenes are never substituted or re-signed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

SCHEMA = "hami-public-sample/1"
DAY = "DAY-20260621-104500-000001"
SEED = 621508
SIZE = 16 * 10
LABEL = "合成示例 · 非工程镜位 · 仅供功能验证"


def environment(root):
    root = Path(root).resolve()
    return dict(
        HAMI_V5_SYNTHETIC=str(root),
        HAMI_V3_OUT=str(root / "v3"),
        HAMI_V4_OUT=str(root / "v4"),
        HAMI_V5_OUT=str(root / "v5"),
        HAMI_V4_WORKERS="2",
        NUMBA_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        BLIS_NUM_THREADS="1",
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(root):
    root = Path(root)
    metadata = json.loads((root / "sample.json").read_text(encoding="utf-8"))
    if (
        metadata["schema"] != SCHEMA
        or metadata["mirrors"] != SIZE
        or metadata["seed"] != SEED
        or metadata["day"] != DAY
        or not metadata["files"]
    ):
        raise ValueError("合成资料版本不匹配，请使用独立的新状态目录")
    for name, expected in metadata["files"].items():
        target = (root / name).resolve()
        if not target.is_relative_to(root.resolve()) or not target.is_file() or digest(target) != expected:
            raise ValueError("合成输入缺失或摘要不匹配，请用新的 --state 重建 " + name)
    return metadata


def ensure(root):
    root = Path(root).resolve()
    if not root.exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".sample-", dir=root.parent) as tmp:
            dest = Path(tmp) / "dataset"
            subprocess.run(
                [sys.executable, "-m", "cspaps.hami_v5.synthetic", "--build", str(dest)],
                env={**os.environ, **environment(dest)},
                check=True,
            )
            check(dest)
            dest.rename(root)
    return check(root)


def layout(folder):
    """A small seeded Cartesian test fixture. No site IDs or site coordinates."""
    import numpy as np

    folder.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parents[1] / "data/twin5/sample.yaml"
    shutil.copyfile(source, folder / "case.yaml")
    rng = np.random.default_rng(SEED)
    assigned = np.zeros(16, int)
    xy = []
    while len(xy) < SIZE:
        x, y = rng.uniform(-555.0, 555.0, size=2)
        k = int((np.degrees(np.arctan2(x, y)) % 360.0) // 22.5)
        if (
            assigned[k] == SIZE // 16
            or np.hypot(x, y) < 150.0
            or any((x - a) ** 2 + (y - b) ** 2 < 16.0**2 for a, b in xy)
        ):
            continue
        assigned[k] += 1
        xy.append((x, y))
    with (
        (folder / "layout.csv").open("w", newline="", encoding="utf-8") as table,
        (folder / "kks_map.csv").open("w", newline="", encoding="utf-8") as ids,
    ):
        pos, names = csv.writer(table), csv.writer(ids)
        pos.writerow(["id", "x", "y", "z"])
        names.writerow(["id", "controller_kks", "pillar_kks", "remark"])
        for i, (x, y) in enumerate(xy, 1):
            pos.writerow([i, f"{x:.6f}", f"{y:.6f}", f"{4.62 + 0.001 * x - 0.002 * y:.6f}"])
            names.writerow([i, f"DEMO-C{i:04}", f"DEMO-P{i:04}", ""])


def build(root):
    import pandas as pd

    from .. import load_case
    from ..field import build_field
    from ..hami import FieldModel
    from ..hami_study import OPERATING_GRID, run_static
    from ..hami_v3.common import BASE, CASE
    from ..hami_v4 import archive, day, day_export
    from ..hami_v4.exchange import load_scene
    from ..hami_v4.spec import OUT, read, write
    from . import afd
    from .model import attach_day

    if OUT != root / "v4" or not CASE.is_relative_to(root):
        raise ValueError("合成示例须在隔离数据目录生成")
    root.mkdir(exist_ok=False, parents=True)
    layout(CASE.parent)
    case = load_case(CASE)
    field = build_field(case)
    model = FieldModel(case, field, OPERATING_GRID)
    BASE.mkdir()
    stamp = pd.Timestamp("2026-06-21T13:42:00+08:00")
    run_static(CASE, BASE, model, stamp, 800.0)
    base = dict(
        optics="joint-rect/1",
        time=stamp.isoformat(),
        dni=800.0,
        mode="single",
        modifier="flow",
        weather="clear",
        pump="constant",
    )
    result = day.run_day(base, name=DAY, window=("2026-06-21T10:30+08:00", "2026-06-21T11:00+08:00"))
    if not result["accepted"]:
        raise ValueError("合成日计划没有通过点间复核")
    day_export.schedule_zip(DAY)
    s, _, _, _, _ = attach_day(DAY)
    if s.n != SIZE or not all(x.startswith("DEMO-") for x in s.kks):
        raise ValueError("合成示例混入非示例数据")
    courses, frozen = [], None
    for code, pump, early, title in (("B", "slow", 0, "慢泵云散"), ("EARLY", "slow", 6, "云提前散开")):
        run = "DEMO-" + code
        cfg = dict(
            base,
            pump=pump,
            weather="break",
            early=early,
            reserve=0.5,
            source="custom",
            mean_kw=26.4,
            b=0.25,
            tail=540,
            cloud=dict(x=0.0, y=300.0, speed=4.0, heading=90.0, radius=555.0, depth=0.8),
        )
        archive.run(cfg, identifier=run, name=LABEL, frozen=frozen)
        meta = read(archive.folder_for(run) / "manifest.json")
        scene = load_scene(archive.folder_for(run), run, meta["files"]["scene.json"])
        frozen = scene.data["branches"]["aps"]["commands"]
        course = afd.lesson(scene, "DEMO")
        course.update(
            number=len(courses) + 1,
            id=code,
            run=run,
            source=LABEL,
            title="合成 · " + title,
            type="合成示例",
            question="比较同一模拟天气下的吸收热量和两路出口响应。",
            citation=LABEL,
        )
        courses.append(course)
    write(root / "lessons.json", courses)
    files = {p.relative_to(root).as_posix(): digest(p) for p in sorted(root.rglob("*")) if p.is_file()}
    write(
        root / "sample.json",
        dict(
            schema=SCHEMA,
            day=DAY,
            seed=SEED,
            mirrors=SIZE,
            files=files,
            notice=LABEL,
            cases=[c["id"] for c in courses],
        ),
    )
    print(LABEL, SIZE, flush=True)


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--build", type=Path, help=argparse.SUPPRESS)
    g.add_argument("--root", type=Path, help="准备或校验显式合成示例")
    args = p.parse_args()
    if args.build:
        build(args.build.resolve())
    else:
        data = ensure(args.root)
        print(data["notice"], data["day"])


if __name__ == "__main__":
    main()
