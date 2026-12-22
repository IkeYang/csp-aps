"""Versioned presentation settings. Rendering never changes an optical state."""

from __future__ import annotations

import math
import os
import platform
import shutil
import subprocess
from pathlib import Path

from ..hami_v4.spec import ROOT, digest, sha
from .assets import location_digest, manifest

RAYS = dict(incident=False, reflected=False, selected=False, contributors=False, count=0, opacity=0.55)
DEFAULTS = dict(
    focusId=None,
    face=None,
    receiverCell=None,
    layer="material",
    saltPaths=False,
    volume=False,
    rays=RAYS,
    budgetSeconds=None,
)


def appearance(options, scene):
    values = {k: options.get(k, v) for k, v in DEFAULTS.items()}
    mid = values["focusId"]
    if mid is not None and (not isinstance(mid, str) or mid not in map(str, scene.data["ids"])):
        raise ValueError("所选镜号不在本次封存镜表内")
    if values["face"] not in (None, "front", "side", "back", "bottom"):
        raise ValueError("无效的单镜观察面")
    c = values["receiverCell"]
    if c is not None and (type(c) is not int or not 0 <= c < math.prod(scene.data["grid"])):
        raise ValueError("所选受热点超出当前网格")
    if values["layer"] not in ("material", "margin", "fd", "afd", "ratio"):
        raise ValueError("请选择材质或受热面定量图层")
    if not all(type(values[k]) is bool for k in ("saltPaths", "volume")):
        raise ValueError("盐路和示意云体开关无效")
    rays = values["rays"]
    if (
        not isinstance(rays, dict)
        or set(rays) != set(RAYS)
        or not all(type(rays[k]) is bool for k in ("incident", "reflected", "selected", "contributors"))
        or type(rays["count"]) is not int
        or not 0 <= rays["count"] <= 96
        or type(rays["opacity"]) not in (int, float)
        or not 0.05 <= rays["opacity"] <= 1
    ):
        raise ValueError("请核对光路开关、抽样数和透明度")
    seconds = values["budgetSeconds"]
    if seconds is not None and (type(seconds) is not int or not 1 <= seconds <= 86400 * 7):
        raise ValueError("请填写 1 秒至 7 天的渲染预算，留空表示不限时")
    return values


def limits():
    # Device workers use pairs within this set. Prefer the middle cores,
    # leaving the first and last quarters available to other workloads.
    cores = (
        sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else list(range(os.cpu_count() or 1))
    )
    if len(cores) >= 8:
        start = len(cores) // 3
        return cores[start : start + min(len(cores) // 4, 6)]
    return cores[: max(1, len(cores) // 2)]


def driver():
    """Only hardware descriptions and selected ordinal numbers enter the budget."""
    allowed = os.getenv("HAMI_V5_RENDER_DEVICES", os.getenv("CUDA_VISIBLE_DEVICES"))
    result = dict(allowed=allowed, cpu=platform.machine(), gpu=[])
    try:
        cpu = Path("/proc/cpuinfo").read_text().splitlines()
        result["cpu"] = next(s.split(":", 1)[-1].strip() for s in cpu if s.startswith("model name"))
    except (OSError, StopIteration):
        pass
    result["cpuSet"] = limits()
    if shutil.which("nvidia-smi") and allowed != "":
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,driver_version,memory.total,uuid",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=5,
                stderr=subprocess.DEVNULL,
            )
            for s in out.splitlines():
                index, name, version, ram, uuid = map(str.strip, s.split(","))
                if allowed is None or any(x in (index, uuid) for x in allowed.split(",")):
                    result["gpu"].append(dict(id=index, name=name, driver=version, memoryMiB=int(ram)))
        except (ValueError, OSError, subprocess.SubprocessError):
            result["unknown"] = True
    return result


def renderer_info():
    base = Path(__file__).parent
    core = base.parent / "hami_v4"
    source = [
        base / f"{n}.py"
        for n in (
            "photography",
            "assets",
            "film_options",
            "film_budget",
            "film_layers",
            "film_dni",
            "render_worker",
            "replay",
            "ground",
            "studio",
        )
    ]
    source += [core / f"{n}.py" for n in ("shots", "exchange", "compose", "timed_scene")]
    source += [
        ROOT / "scripts" / f"{n}.py"
        for n in ("hami_blender_assembly", "hami_v4_blender", "build_hami_blender_scene")
    ]
    bp = Path(os.environ.get("HAMI_BLENDER_PYTHON", Path.home() / ".cache/cspaps-blender/bin/python"))
    version = None
    if bp.is_file():
        try:
            version = subprocess.check_output(
                [str(bp), "-c", "from importlib.metadata import version;print(version('bpy'))"],
                timeout=8,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            pass
    summary = dict(
        schema="aps-film/2",
        assets=manifest(),
        blender=version,
        devices=driver(),
        code=digest({f.name: sha(f) if f.is_file() else None for f in source}),
    )
    return dict(summary, signature=digest(summary))


def pipeline(scene):
    return dict(
        renderer_info(),
        locationSha=location_digest(scene.data["ids"], scene.xyz),
        terrain=digest(scene.data["terrain"]),
    )
