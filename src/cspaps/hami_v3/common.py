"""Immutable B00 inputs and shared optical conventions for the Hami V3 studies."""
from __future__ import annotations

import csv
import hashlib
import os
import json
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cspaps import load_case, sun
from cspaps.field import build_field
from cspaps.hami import (Beams, FieldModel, PANEL_NAMES, SERIES_PATHS, PATH_INDEX,
                         beams_at, panel_heat, make_aims, RATED_FLOW, salt_temperatures)
from cspaps.hami_study import OPERATING_GRID, FINE_GRID, INVENTORY_CASES_KG
from cspaps.receiver import build_grid

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(os.environ.get("HAMI_V3_OUT", ROOT / "results" / "hami_v3")).expanduser().resolve()
BASE = OUT / "B00-original"
CASE = OUT / "cases" / "B00" / "cases" / "hami_phase1" / "case.yaml"
GRIDS = (OPERATING_GRID, FINE_GRID, (768, 192))
NOTE = "模拟 AFD，仅用于研究，未经哈密厂方核准"
NAMES = np.array(PANEL_NAMES)
MASS = np.array(INVENTORY_CASES_KG)
BRANCH = np.argsort(PATH_INDEX.ravel()) // 8


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def key(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:20]


def json_safe(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o).__name__)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, default=json_safe,
                               indent=2), encoding="utf8")


def csv_out(path, rows, **kwargs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig", **kwargs)


def masked(b, active):
    return Beams(b.aim, b.t, b.sigma, b.power * active, b.visibility, b.solar,
                 None if b.unobstructed is None else b.unobstructed*active)


def subset(b, idx):
    return Beams(b.aim[idx], b.t[idx], b.sigma[idx], b.power[idx])


def incident(b, grid, on=None):
    """kW/m², point values at cell centres. DNI has already been included."""
    if on is not None:
        b = masked(b, on)
    if hasattr(grid, 'project'):
        return grid.project(b)
    return b.grouped(grid, np.zeros(len(b.power), dtype=np.int64), 1)[0] / 1000.


def heat(q_kw, grid):
    return panel_heat(1000. * q_kw, grid)


def means(outlets):
    """Two × eight train-ordered outlets -> 16 panel-average temperatures in compass order."""
    t = np.asarray(outlets)
    inlet = np.empty_like(t, dtype=float)
    inlet[..., 0] = 290.
    inlet[..., 1:] = t[..., :-1]
    return ((inlet+t)*.5).reshape(t.shape[:-2]+(16,))[..., np.argsort(PATH_INDEX.ravel())]


def location(grid, k):
    if hasattr(grid, "reason"):
        return dict(panel=PANEL_NAMES[grid.panel[k]], az_deg=float(grid.azimuth_deg[k]),
                    z_m=float(grid.z[k]), cell=int(k), reason=str(grid.reason[k]))
    return dict(panel=PANEL_NAMES[grid.panel[k]], az_deg=grid.azimuth_deg[k % grid.shape[1]],
                z_m=grid.z[k // grid.shape[1]], cell=int(k))


def allowed(kks, status=None):
    if kks.controller_kks.isna().any() or kks.controller_kks.duplicated().any():
        raise ValueError("控制箱 KKS 缺失或重复")
    for name in ("column_kks","pillar_kks"):
        if name in kks and (kks[name].isna().any() or kks[name].duplicated().any()
                            or set(kks[name]) & set(kks.controller_kks)):
            raise ValueError("立柱 KKS 缺失、重复或与控制箱重叠")
    valid = kks.remark.astype("string").fillna("").eq("").to_numpy(dtype=bool,copy=True)
    if status is not None:
        table = status.set_index("controller_kks", verify_integrity=True)
        if set(table.index) != set(kks.controller_kks) or not table.available.isin([0, 1]).all():
            raise ValueError("可用清单须完整覆盖候选镜 KKS，状态须为 0 或 1")
        valid &= table.loc[kks.controller_kks, "available"].to_numpy(bool)
    return valid


@dataclass(frozen=True)
class Snapshot:
    model: FieldModel
    kks: np.ndarray
    available: np.ndarray
    grids: tuple
    pose: np.ndarray
    mask: np.ndarray
    meta: dict
    vector: np.ndarray
    dni: float
    start: pd.Timestamp
    signature: str

    @property
    def n(self):
        return self.model.field.n

    @property
    def sector(self):
        return self.model.sector

    def beams(self, pose=None, vector=None, dni=None, *, on=None):
        az, z = make_aims(self.model.case, self.sector, self.pose if pose is None else pose)
        return beams_at(self.model.case, self.model.field.xyz, az, z,
                        self.vector if vector is None else vector, self.dni if dni is None else dni,
                        on=on, review=self.model.review)


def snapshot(time=None, dni=None, status=None, *, case_path=CASE, baseline=BASE):
    case = load_case(case_path)
    model = FieldModel(case, build_field(case), OPERATING_GRID)
    crosswalk = Path(case_path).with_name("kks_map.csv")
    kks = pd.read_csv(crosswalk).set_index("id")
    if (not kks.index.is_unique or set(kks.index) != set(model.field.ids)
            or not {"column_kks","pillar_kks"}.intersection(kks.columns)):
        raise ValueError("镜号和双 KKS 清单未一一对应")
    kks = kks.loc[model.field.ids]
    meta = json.loads((baseline/"case.json").read_text(encoding="utf8"))
    layout = case.resolve(case.field.layout_file)
    if meta["layout_sha256"] != sha(layout) or list(PANEL_NAMES) != meta["panels"]:
        raise ValueError("B00 镜位或屏序不匹配")
    with np.load(baseline/"static.npz") as raw:
        from cspaps.hami_files import STATIC_FILES, result_digest
        if (str(raw["digest"]) != result_digest(baseline, STATIC_FILES)
                or not np.array_equal(raw["mirror_ids"], model.field.ids)
                or not np.array_equal(raw["sectors"], model.sector)):
            raise ValueError("B00 静态点、镜号或扇区与基准不符")
        mask = np.unpackbits(raw["masks"], axis=1, count=model.field.n).astype(bool)
    with (baseline/"static.csv").open(encoding="utf-8-sig",newline="") as stream:
        pose=np.array([(float(r["azimuth_deg"]),float(r["z_m"])) for r in csv.DictReader(stream)])
    start = pd.Timestamp(time or meta["time"])
    tz = case.site.timezone
    start = start.tz_localize(tz) if start.tz is None else start.tz_convert(tz)
    el, az = sun.solar_position(pd.DatetimeIndex([start]), case.site)
    dni = float(meta["dni"] if dni is None else dni)
    if not 0 < dni <= 1500 or not el[0] > 0:
        raise ValueError("请指定日照工况和有效 DNI")
    vector = sun.sun_vector(el[0], az[0])
    grids = (model.grid, *(build_grid(case.receiver, *size) for size in GRIDS[1:]))
    available = allowed(kks, status)
    signature = key(np.array([sha(case_path), sha(layout), sha(crosswalk), start.isoformat(),
                              sha(baseline/"static.npz"), str(dni)]), available)
    return Snapshot(model, kks.controller_kks.to_numpy(str), available, grids, pose, mask, meta,
                    vector, dni, start, signature)
