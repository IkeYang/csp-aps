"""Lightweight result checks shared by the solver, browser and Blender."""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np

STATIC_FILES = ("case.json", "static.csv", "static_comparison.csv", "static_series_temperatures.csv")
REPLAY_FILES = (*STATIC_FILES, "dynamic.csv", "dynamic_series_temperatures.csv")


def result_digest(folder, files):
    """Bind mirror masks and flux to the operating point and the exact CSV rows."""
    h = hashlib.sha256()
    for name in files:
        h.update((folder / name).read_bytes())
    return h.hexdigest()


def read_table(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def checked_arrays(folder, meta, layout, ids, *, dynamic):
    """Return arrays only if mirror, operating point and result identifiers all agree."""
    files = REPLAY_FILES if dynamic else STATIC_FILES
    expected = meta.get("layout_sha256")
    if expected != hashlib.sha256(layout.read_bytes()).hexdigest() or len(ids) != meta["mirrors"]:
        raise ValueError("镜位坐标或数量与本次工况不一致，请重新求解")
    with np.load(folder / ("replay.npz" if dynamic else "static.npz")) as data:
        if (not np.array_equal(data["mirror_ids"], ids) or str(data["source"]) != meta["source"]
                or "digest" not in data or str(data["digest"]) != result_digest(folder, files)):
            raise ValueError("镜位、工况或仿真批次不匹配，请重新运行 APS")
        maps, masks, sectors = data["maps"], data["masks"], data["sectors"]
    shape = (2 * (meta["duration_s"] // meta["dt_s"] + 1), 2) if dynamic else (2,)
    if (maps.shape != (*shape, int(np.prod(meta["grid"]))) or masks.shape != (*shape, (len(ids) + 7) // 8)
            or not np.isfinite(maps).all() or maps.min() < 0 or sectors.shape != ids.shape
            or not np.all((0 <= sectors) & (sectors < len(meta["panels"])))):
        raise ValueError("热流网格、逐镜状态或扇区序列无效")
    return maps, masks, sectors
