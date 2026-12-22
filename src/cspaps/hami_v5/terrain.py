"""Optional display terrain shared by the real-time viewer and Blender."""

from __future__ import annotations

import base64
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

TERRAIN = Path(__file__).resolve().parents[1] / "data/twin5/terrain.json"


def read_terrain(file=TERRAIN):
    payload = Path(file).read_bytes()
    data = json.loads(payload)
    z = np.frombuffer(base64.b64decode(data["heights"], validate=True), dtype="<f4")
    if (data.get("schema") != "hami-visual-terrain-1" or data["shape"] != [181, 181]
            or data["stepM"] != 400 or data["extentM"] != 36000 or z.size != 181**2
            or not np.isfinite(z).all()):
        raise ValueError("远景地形资产校验失败")
    return data, z.reshape(data["shape"]), hashlib.sha256(payload).hexdigest()


@lru_cache(maxsize=1)
def terrain_view():
    if not TERRAIN.is_file():
        return None
    record, _, tag = read_terrain()
    return dict(record, sha=tag)
