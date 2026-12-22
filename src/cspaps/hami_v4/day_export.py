"""Export the applied integer schedule with its original KKS order, including advanced switches."""

from __future__ import annotations

import csv
import io
import os
import re
import tempfile
import threading
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from ..hami_v3.common import NAMES, key, sha
from .archive import safe_id
from .plans import static_snapshot
from .resources import ensure_capacity
from .spec import NOTE, OUT, digest, raw, read, write

_LOCK = threading.Lock()
SCHEMA = "hami-schedule-1"


def checked_plan(row, scenario, available, root):
    # An advanced switch inherits the NEXT mask. Reading the original static
    # plan would silently reintroduce the very crossing that was repaired.
    token = row.get("applied") or row["token"]
    if not re.fullmatch(r"[a-f0-9]{64}", token):
        raise ValueError("静态镜单编号无效")
    folder = root / token
    meta = read(folder / "plan.json")
    data = folder / "plan.npz"
    if (
        meta["scenario_id"] != scenario
        or meta["token"] != token
        or meta["plan_id"] != row["plan_id"]
        or sha(data) != meta["payload_sha256"]
    ):
        raise ValueError("日计划与静态镜单摘要不匹配")
    with np.load(data, allow_pickle=False) as z:
        pose, on = z["pose"], z["on"]
    if (
        pose.shape != (len(available), 2)
        or on.shape != available.shape
        or on.dtype != np.bool_
        or np.any(on & ~available)
        or not np.isfinite(pose[on]).all()
        or on.sum() != row["online"]
        or key(pose, on) != row["plan_id"]
    ):
        raise ValueError("实际瞄准点、镜单或可用镜清单不一致")
    return on, pose


def schedule_zip(identifier, rebuild=False):
    with _LOCK:
        folder = OUT / "days" / safe_id(identifier)
        day = read(folder / "result.json")
        rows = day["rows"]
        if identifier != day["day_id"] or digest(rows) != day["digest"] or not rows:
            raise ValueError("日计划摘要不匹配")
        code = digest(dict(result=day, format=SCHEMA))
        target, seal = folder / "schedule.zip", folder / "schedule.sha.json"
        if not rebuild and target.exists() and seal.exists():
            metadata = read(seal)
            if metadata.get("source") == code and metadata.get("sha256") == sha(target):
                return target
        ensure_capacity(folder)
        snap = static_snapshot(day["cfg"])
        n = len(snap.kks)
        pose = np.empty((len(rows), n, 2), float)
        on = np.empty((len(rows), n), bool)
        for j, row in enumerate(rows):
            on[j], pose[j] = checked_plan(row, day["scenario_id"], snap.available, OUT / "plans")
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            cache = Path(tmp)
            np.savez_compressed(
                cache / "schedule.npz",
                day_id=identifier,
                time=[r["time"] for r in rows],
                plan_id=[r["plan_id"] for r in rows],
                applied=[bool(r.get("applied")) for r in rows],
                dni=[r["dni"] for r in rows],
                kks=snap.kks.astype(str),
                mirror_id=snap.model.field.ids,
                sector=NAMES[snap.sector],
                xyz=snap.model.field.xyz,
                available=snap.available,
                on=on,
                pose=pose,
                notice=NOTE,
                scenario_id=day["scenario_id"],
            )
            with ZipFile(cache / "schedule.zip", "w", ZIP_DEFLATED, compresslevel=3) as z:
                for name in (
                    "day.csv",
                    "intervals.csv",
                    "corrections.csv",
                    "clock.csv",
                    "result.json",
                    "input.json",
                ):
                    if (folder / name).exists():
                        z.write(folder / name, name)
                z.write(cache / "schedule.npz", "schedule.npz")
                z.writestr(
                    "README.txt",
                    f"""哈密一期 · {identifier} · {NOTE}
共 {len(rows)} 个日计划时刻，{n} 面候选镜。北京时间，角度从北顺时针，高度相对项目镜场坐标基准。
times 中每个 CSV 对应一个离散时刻。online 为 0 时不提供有效瞄准点。禁止直接用于下发。
day.csv 中 applied 非空代表提前切换。intervals.csv 中 superseded 为 False 的行用于最后一轮离散判定。
schedule.npz 使用 NumPy 无 pickle 加载。on[时刻,镜号索引] 为投入布尔值，
pose[时刻,镜号索引,:] 为方位角 ° 与高度 m，仅 on 为真时有效。镜号索引查 kks 和 mirror_id。
保留未投入时的原始数组仅供复核镜单摘要。xyz 为东、北、回转中心高程 m。
研究模型，未模拟启停或连续扫掠。离散复核结果见 result.json 的 accepted 和 unresolved。
""",
                )
                z.writestr(
                    "manifest.json",
                    raw(
                        dict(
                            schema=SCHEMA,
                            day_id=identifier,
                            source=code,
                            steps=len(rows),
                            mirrors=n,
                            scenario_id=day["scenario_id"],
                            notice=NOTE,
                            accepted=day["accepted"],
                            npz_sha256=sha(cache / "schedule.npz"),
                        )
                    ),
                )
                ids = snap.model.field.ids.tolist()
                tags = snap.kks.tolist()
                panels = NAMES[snap.sector].tolist()
                ok = snap.available.astype(int).tolist()
                for i, r in enumerate(rows):
                    stream = io.StringIO(newline="")
                    out = csv.writer(stream)
                    out.writerow(
                        [
                            "time",
                            "plan_id",
                            "id",
                            "kks",
                            "sector",
                            "available",
                            "online",
                            "az_deg",
                            "height_m",
                        ]
                    )
                    out.writerows(
                        (
                            r["time"],
                            r["plan_id"],
                            mid,
                            kks,
                            p,
                            valid,
                            int(state),
                            xy[0] if state else "",
                            xy[1] if state else "",
                        )
                        for mid, kks, p, valid, state, xy in zip(
                            ids, tags, panels, ok, on[i].tolist(), pose[i].tolist()
                        )
                    )
                    stamp = r["time"][11:19].replace(":", "")
                    z.writestr(f"times/{i + 1:03d}_{stamp}.csv", stream.getvalue().encode("utf-8-sig"))
            write(cache / seal.name, dict(source=code, sha256=sha(cache / target.name)))
            os.replace(cache / target.name, target)
            os.replace(cache / seal.name, seal)
        return target
