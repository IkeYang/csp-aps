"""Read the independent dense receiver export only when it matches the archived run."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..hami_v3.common import sha
from ..hami_v4.spec import OUT


@lru_cache(maxsize=3)
def _load(
    file: Path,
    mtime: int,
    size: int,
    checksum: str,
    grid: str,
    panels: tuple,
    bottom: float,
    height: float,
    check: float,
):
    if sha(file) != checksum:
        raise ValueError("密网导出摘要不符")
    na, nz = map(int, grid.split("×"))
    if na % 16 or min(na, nz) < 1 or na * nz > 2000000:
        raise ValueError("密网维度不合法")
    data = pd.read_csv(file)
    index = np.arange(nz * na)
    if not np.array_equal(data.cell, index) or not np.array_equal(
        data.panel, np.asarray(panels)[(index % na) * 16 // na]
    ):
        raise ValueError("密网格号、屏序或朝向不符")

    def agree(actual, expected):
        if not np.isfinite(actual).all() or not np.allclose(actual, expected, rtol=0.0, atol=1e-8):
            raise ValueError("密网坐标或判据与源帧不一致")

    agree(data.az_deg, ((index % na) + 0.5) * 360 / na)
    agree(data.height_m, bottom + (index // na + 0.5) * height / nz)
    summary = {}
    for branch in ("hold", "aps"):
        q, limit, line, left, raw = (
            data[f"{branch}_{x}"].to_numpy() for x in ("FD", "AFD", "check", "left", "physical")
        )
        agree(line, check * limit)
        agree(left, line - q)
        agree(raw, limit - q)
        cell = int(left.argmin())
        summary[branch] = dict(
            grid=grid,
            count=len(index),
            over=int((left < 0).sum()),
            minimum=float(left[cell]),
            panel=str(data.panel.iat[cell]),
            cell=cell,
            sha256=checksum,
        )
    return summary


def archived_dense(model, branch, row):
    """Absence never upgrades a coarse count to a dense one."""
    root = OUT / "validation" / "receiver"
    path, source = root / "B112.csv.gz", root / "source.json"
    if not (path.is_file() and source.is_file()) or branch not in ("hold", "aps"):
        return None
    d = model.data
    try:
        meta = json.loads(source.read_text(encoding="utf-8"))
        if (
            meta["id"] != d["id"]
            or meta["scene"] != model.signature
            or meta["time_s"] != row["t"]
            or meta["unit"] != "kW/m²"
        ):
            return None
        st, rec = path.stat(), d["receiver"]
        dense = _load(
            path,
            st.st_mtime_ns,
            st.st_size,
            meta["files"][path.name],
            meta["grid"],
            tuple(d["panels"]),
            rec["bottom"],
            rec["height"],
            d["check"],
        )[branch]
        if (
            not row["valid"]
            or abs(row["left"] - dense["minimum"]) > 1e-7
            or row["tight"]["cell"] != dense["cell"]
            or row["tight"]["grid"] != dense["grid"]
        ):
            raise ValueError("密网最小位置与封存帧不符")
        return dict(dense, valid=True, run=d["id"], at=row["t"], source=path.name)
    except (OSError, KeyError, TypeError, IndexError, ValueError, ArithmeticError):
        return dict(valid=False, reason="独立密网读取或校核失败，暂停密网计数")
