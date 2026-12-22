"""Read a sealed slice of the virtual monitor in the console or Blender.

Keep this reader importable with only NumPy in the Blender environment.
Each frame is a recorded observation. There is no optical recalculation or
interpolation across a change of mirror state.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

if __package__ == "hami_v5":  # Isolated Blender interpreter.
    from hami_v4.exchange import decoded, encoded
else:
    from ..hami_v4.exchange import decoded, encoded

SCHEMA = "hami-twin-replay-1"
MAX_FRAMES = 61
FIELDS = ("on", "pose", "fd", "afd", "trans", "sun", "dni", "power", "sigma")
GEOMETRY = ("id", "xyz", "ids", "kks", "sectors", "available", "terrain", "receiver", "grid",
            "check", "panels", "paths", "simulationDate", "mirrorCount")


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_capture(root, run_id=None, expected=None):
    root = Path(root)
    payload = (root / "scene.json").read_bytes()
    signature = hashlib.sha256(payload).hexdigest()
    seal = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    data = json.loads(payload)
    if (seal["schema"] != SCHEMA or data["version"] != SCHEMA or seal["id"] != data["id"]
        or seal["sha"] != signature or (expected and expected != signature)
        or (run_id and run_id != data["id"]) or data["source"] != "virtual"
        or seal["fields"] != data["fields"] or file_hash(root / "frames.npz") != data["fields"]
        or seal.get("terrain") != data.get("terrainSha")
        or (data.get("terrainSha") and file_hash(root / "terrain.json") != data["terrainSha"])):
        raise ValueError("虚拟实时片段封存摘要不一致")
    with np.load(root / "frames.npz", allow_pickle=False) as handle:
        fields = {k: handle[k] for k in FIELDS}
        for name in ("visibility","towerShadow"):
            if name in handle:
                fields[name] = handle[name]
    replay = Replay(data, fields, signature)
    first, last = replay.records[0], replay.records[-1]
    metadata = dict(session=data["session"], source="virtual", firstSeq=first["seq"], lastSeq=last["seq"],
                    firstSimAt=first["simAt"], lastSimAt=last["simAt"], frames=len(replay.records),
                    duration=data["end"], eventCount=len(data["events"]))
    if (any(seal.get(k) != v for k, v in metadata.items())
            or any(e.get("session") != data["session"] or e.get("source") != "virtual"
                   or not first["simSecond"] <= e["simSecond"] <= last["simSecond"] for e in data["events"])):
        raise ValueError("虚拟片段的会话、帧时钟或事件不一致")
    return replay


class Replay:
    def __init__(self, data, fields, signature):
        self.data, self.signature = data, signature
        self.xyz = decoded(data["xyz"]).reshape(-1, 3)
        self.sector = decoded(data["sectors"], "u1")
        self.available = decoded(data["available"], "u1").astype(bool)
        self.records = data["branches"]["recorded"]["frames"]
        n, t = len(self.xyz), len(self.records)
        grid = tuple(data["grid"])
        shapes = {"on": (t, n), "pose": (t, n, 2), "fd": (t, *grid), "afd": (t, *grid), "trans": (t, n),
                  "sun": (t, 3), "dni": (t,), "power": (t, n), "sigma": (t, n)}
        if (not 2 <= t <= MAX_FRAMES or n != data["mirrorCount"]
            or n != len(self.sector) or n != len(self.available) or n != len(data["ids"]) or n != len(data["kks"])
            or not np.isfinite(self.xyz).all() or np.any(self.sector >= 16) or len(data["panels"]) != 16
            or list(data["branches"]) != ["recorded"] or data["start"] != 0 or data["end"] != t-1
            or any(fields[k].shape != sizes or (
                k != "afd" and not np.isfinite(fields[k]).all()) for k, sizes in shapes.items())):
            raise ValueError("虚拟片段的镜位、采样网格或数据维度无效")
        for name in ("visibility", "towerShadow"):
            z = fields.get(name)
            if z is not None and (z.shape != (t,n) or not np.isfinite(z).all() or (z < 0).any() or (z > 1).any()):
                raise ValueError("片段遮挡数据不完整或超出比例范围")
        on = fields["on"]
        if (on.dtype != np.dtype(bool) or np.any(on & ~self.available)
            or np.any((fields["trans"] < 0) | (fields["trans"] > 1))
            or np.any(fields["fd"] < 0) or np.any(fields["afd"] < 0) or np.isinf(fields["afd"]).any()
            or np.any(fields["dni"] < 0) or np.any(fields["power"] < 0) or np.any(fields["sigma"] <= 0)
            or np.any(abs(np.linalg.norm(fields["sun"], axis=1) - 1.) > 1.e-7)):
            raise ValueError("虚拟片段的镜单、DNI、入射或约束无效")
        if len(data["clouds"]) != t or len(data["weatherStates"]) != t:
            raise ValueError("云影时钟不匹配")
        self.knots = np.arange(t, dtype=float)
        self.unit = fields["trans"]
        self.sun = fields["sun"][0]
        self.fields = fields
        self.controls = {}
        for i, r in enumerate(self.records):
            if (r["action"] != i or r["t"] != i or r["phase"] != i
                or r["seq"] != data["firstSeq"] + i or r["session"] != data["session"]
                or r["simSecond"] != self.records[0]["simSecond"] + i
                or r["scene"] != f'{r["session"]}-{r["seq"]:08d}'
                or r["quality"] != "good" or r["online"] != int(on[i].sum())
                or data["controls"][str(i)] != {"count": r["online"], "plan": r["plan"]}):
                raise ValueError("只支持同一会话内连续、有效的同源快照")
            q, afd = fields["fd"][i], fields["afd"][i]
            # Older archives contain regular grid extrema only. With independent
            # witnesses, validate BOTH channels and the governing live reading.
            peak = float(q.max())
            valid = bool(np.isfinite(afd).all())
            gap = float((data["check"] * afd - q).min()) if valid else None
            if (valid != r["valid"] or abs(peak - r.get("gridFD",r["fd"])) > 1.e-6
                    or valid and abs(gap - r.get("gridMargin",r["left"])) > 1.e-6):
                raise ValueError("片段热流网格与运行读数不一致")
            point = r.get("witness")
            if point:
                if (not valid or not np.isfinite([point[k] for k in ("fd","afd","peak","margin","z_m","az_deg")]).all()
                        or point["panel"] not in data["panels"] or point["fd"] < 0 or point["afd"] < 0
                        or point["peak"] < point["fd"] or point["count"] < 1
                        or abs(data["check"] * point["afd"] - point["fd"] - point["margin"]) > 1.e-6):
                    raise ValueError("独立检查点与复核判据不一致")
                governing = "witness" if point["margin"] < gap else "grid"
                peak, gap = max(peak, point["peak"]), min(gap, point["margin"])
                if r.get("governing") != governing:
                    raise ValueError("片段主导判据不一致")
            if (abs(peak - r["fd"]) > 1.e-6 or valid and abs(gap - r["left"]) > 1.e-6
                    or not valid and r["left"] is not None):
                raise ValueError("全场极值与运行读数不一致")
            self.controls[i] = on[i], fields["pose"][i], q

    def sun_for(self, action):
        return self.fields["sun"][action]

    def dni_for(self, action):
        return float(self.fields["dni"][action])

    def frame(self, branch, sec, side="after"):
        if branch != "recorded" or side not in ("after", "before") or not np.isfinite(sec) or not 0 <= sec <= self.data["end"]:
            raise ValueError("时刻超出已封存的虚拟实时片段")
        i = int(np.searchsorted(self.knots, sec + 1.e-9, side="right") - 1)
        on, pose, fd = self.controls[i]
        radius = self.data["receiver"]["radius"]
        angle = np.radians(pose[:, 0])
        aims = np.column_stack([radius * np.sin(angle), radius * np.cos(angle), pose[:, 1]])
        ray = aims - self.xyz
        ray /= np.linalg.norm(ray, axis=1)[:, None]
        normals = ray + self.sun_for(i)
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        normals[~on] = [0., 0., 1.]
        tau, afd = self.unit[i], self.fields["afd"][i]
        check = float(self.data["check"]) * afd
        return dict(record=self.records[i], mask=on, pose=pose, normals=normals, aims=aims, tau=tau,
                    dni=tau * self.dni_for(i), fd=fd, L=afd, check=check, margin=check - fd)

    def display(self, sec):
        from .ground import distribution
        f = self.frame("recorded", sec)
        r = f["record"]
        i = r["action"]
        clouds, phase = self.data["weatherStates"][i]
        review = dict(r["review"], fd64=encoded(f["fd"]), afd64=encoded(f["L"])) if "review" in r else None
        visibility = {k:encoded(self.fields[k][i],"<f4") for k in ("visibility","towerShadow") if k in self.fields}
        return dict(**visibility, review=review, witness=r.get("witness"), id=r["scene"], kind="recording", layout=self.data["layoutId"], seq=r["seq"],
                    sampledAt=r["sampledAt"], simAt=r["simAt"], at=r["t"], plan=r["plan"], grid=self.data["grid"],
                    fd=encoded(f["fd"], "<f4"), afd=encoded(f["L"], "<f4"), on=encoded(f["mask"], "u1"),
                    pose=encoded(f["pose"], "<f4"), sigma=encoded(self.fields["sigma"][i], "<f4"),
                    power=encoded(self.fields["power"][i], "<f4"), trans=encoded(f["tau"], "<f4"),
                    sun=self.sun_for(i).tolist(), clouds=clouds, phase=phase, hot=int(f["fd"].argmax()),
                    ground=distribution(self.dni_for(i), f["tau"], clouds, phase, self.sector, f["mask"]),
                    low=int(f["margin"].argmin()) if r["valid"] else None, limitValid=r["valid"],
                    source="virtual-model", archived=r)
