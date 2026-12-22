"""The single scene reader used by the numerical checks and Blender's isolated NumPy interpreter."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import numpy as np


def encoded(values, kind="<f8"):
    return base64.b64encode(np.ascontiguousarray(values, dtype=kind).tobytes()).decode("ascii")


def decoded(text, kind="<f8"):
    return np.frombuffer(base64.b64decode(text, validate=True), dtype=kind)


def load_scene(root, run_id=None, expected=None, *, pending=False):
    root = Path(root)
    manifest = json.loads(
        (root / ("manifest.tmp" if pending else "manifest.json")).read_text(encoding="utf8")
    )
    data = (root / "scene.json").read_bytes()
    sig = hashlib.sha256(data).hexdigest()
    if sig != manifest["files"]["scene.json"] or (expected is not None and expected != sig):
        raise ValueError("场景数据校验失败")
    model = json.loads(data)
    if (
        model["id"] != manifest["id"]
        or model["version"] != manifest["version"]
        or model["scenario"]["id"] != manifest["scenario_id"]
        or model["config_digest"] != manifest["config_digest"]
        or model["cfg"] != manifest["cfg"]
        or model["input_id"] != manifest["input_id"]
        or model["origin"] != manifest["origin"]
        or model.get("pacing") != manifest.get("pacing")
        or model.get("motion") != manifest.get("motion")
        or model["scenario"] != manifest["scenario"]
        or {k: v["summary"] for k, v in model["branches"].items()} != manifest["summary"]
        or (run_id is not None and model["id"] != run_id)
    ):
        raise ValueError("运行编号或限值版本不匹配")
    return Scene(model, sig)


class Scene:
    def __init__(self, data, signature=""):
        self.data = data
        self.signature = signature
        self.xyz = decoded(data["xyz"]).reshape(-1, 3)
        self.sun = np.array(data["sun"])
        self.sector = decoded(data["sectors"], "u1")
        self.available = decoded(data["available"], "u1").astype(bool)
        self.knots = np.array(data["knots"])
        self.unit = decoded(data["trans"]).reshape(len(self.knots), -1)
        self.shape = decoded(data["shape"]).reshape(data["grid"])
        if (
            len(self.knots) < 2
            or np.any(np.diff(self.knots) <= 0)
            or not np.isfinite(self.knots).all()
            or not np.isfinite(self.unit).all()
            or np.any((self.unit < 0) | (self.unit > 1))
            or not np.isfinite(self.xyz).all()
            or not np.isfinite(self.sun).all()
            or abs(np.linalg.norm(self.sun) - 1) > 1.0e-7
            or len(data["panels"]) != 16
            or not np.isfinite(self.shape).all()
            or (self.shape < 0).any()
        ):
            raise ValueError("太阳矢量、云影时钟或限值无效")
        self.panels = np.tile(
            np.arange(self.shape.shape[1]) * 16 // self.shape.shape[1], (self.shape.shape[0], 1)
        )
        self.controls = {}
        self.clocks = {}
        motion = data.get("motion")
        if motion is not None:
            selection = motion["indices"]
            if (not selection or len(set(selection)) != len(selection)
                    or any(type(i) is not int or not 0 <= i < len(self.xyz) for i in selection)
                    or motion["kks"] != [data["kks"][i] for i in selection]):
                raise ValueError("改瞄轨迹镜号与基准不匹配")
            base_pose = decoded(data["controls"]["0"]["pose"]).reshape(-1, 2)
        for name, c in data["controls"].items():
            n = len(self.xyz)
            on = decoded(c["on"], "u1").astype(bool)
            if len(on) != n or np.any(on & ~self.available) or int(on.sum()) != c["count"]:
                raise ValueError("镜单或投入数不匹配")
            shared = c.get("shared_pose", False)
            if shared and (name=="0" or "pacing" not in data):
                raise ValueError("共享镜面几何缺少分批基准")
            if c.get("motion_patch"):
                if not motion or name == "0" or shared or c["on"] != data["controls"]["0"]["on"]:
                    raise ValueError("运动补丁缺少同镜单的轨迹基准")
                pose = base_pose.copy()
                pose[selection] = decoded(c["pose"]).reshape(len(selection), 2)
            else:
                pose = decoded(data["controls"]["0"]["pose"] if shared else c["pose"]).reshape(n, 2)
            q = decoded(c["q"]).reshape(-1, *data["grid"])
            first = c.get("q_first",0)
            if (type(first) is not int or first<0 or len(q)<2 or first+len(q)>len(self.knots)
                or (len(q)!=len(self.knots) and "pacing" not in data and not motion)):
                raise ValueError("分批热图的天气区间无效")
            if not np.isfinite(pose).all() or not np.isfinite(q).all() or (q < -1e-8).any():
                raise ValueError("镜面姿态或能流数值无效")
            self.controls[int(name)] = (on, pose, q)
        if (
            len(data["kks"]) != len(self.xyz)
            or self.unit.shape[1] != len(self.xyz)
            or len(self.sector) != len(self.xyz)
            or np.any(self.sector >= 16)
        ):
            raise ValueError("镜位维度不匹配")
        for label, b in data["branches"].items():
            ts = np.array([v["t"] for v in b["frames"]], float)
            if (
                not len(ts)
                or np.any(np.diff(ts) < 0)
                or not np.isfinite(ts).all()
                or ts[0] != data["start"]
                or ts[-1] != data["end"]
                or b["id"] != data["id"]
                or b["branch"] != label
            ):
                raise ValueError("时间轴或分支不匹配")
            for f in b["frames"]:
                if f["action"] not in self.controls or len(f["factor"]) != 16 or not np.isfinite(f["phase"]):
                    raise ValueError("执行状态与光学库不匹配")
                if f["valid"] and not np.isfinite(np.asarray(f["factor"], float)).all():
                    raise ValueError("有效标识与限值不匹配")
                if "pacing" in data or motion:
                    self._field_index(f)
            for d in b["decisions"]:
                selected = d.get("selected") or {}
                if d["issue"] < ts[0] or d["published"] < d["issue"] or d["published"] > ts[-1]:
                    raise ValueError("预测发布时间不在事件窗口")
                for f in d["projection"] + selected.get("forecast", []):
                    if f["action"] not in self.controls or not d["issue"] <= f["t"] <= d["end"]:
                        raise ValueError("预测镜单或前视时间不匹配")
                    if "pacing" in data or motion:
                        self._field_index(f)
            self.clocks[label] = ts

    def _field_index(self,f):
        j = int(np.clip(np.searchsorted(self.knots, f["phase"], side="right") - 1, 0, len(self.knots)-2))
        k = j - self.data["controls"][str(f["action"])].get("q_first",0)
        if k<0 or k+1>=len(self.controls[f["action"]][2]):
            raise ValueError("当前镜单未存对应天气相位的光斑")
        return j,k

    def frame(self, branch, sec, side="after"):
        if side not in ("before", "after"):
            raise ValueError("未知生效时序")
        if branch not in self.clocks:
            raise ValueError("分支不存在")
        t = self.clocks[branch]
        if not np.isfinite(sec) or sec < t[0] - 1.0e-8 or sec > t[-1] + 1.0e-8:
            raise ValueError("时刻超出已复核窗口")
        idx = int(np.clip(np.searchsorted(t, sec + 1.0e-9, side="right") - 1, 0, len(t) - 1))
        if side == "before" and abs(t[idx] - sec) < 1.0e-8:
            idx = int(np.searchsorted(t, t[idx]))
        return self.at(self.data["branches"][branch]["frames"][idx])

    def at(self, f):
        t = f["phase"]
        j,k = self._field_index(f)
        u = np.clip((t - self.knots[j]) / (self.knots[j + 1] - self.knots[j]), 0.0, 1.0)
        on, pose, fields = self.controls[f["action"]]
        tau = self.unit[j] + u * (self.unit[j + 1] - self.unit[j])
        fd = fields[k] + u * (fields[k + 1] - fields[k])
        limit = self.shape * np.asarray(f["factor"], float)[self.panels]
        angle = np.radians(pose[:, 0])
        radius = self.data["receiver"]["radius"]
        aims = np.column_stack([radius * np.sin(angle), radius * np.cos(angle), pose[:, 1]])
        ray = aims - self.xyz
        ray /= np.linalg.norm(ray, axis=1)[:, None]
        normals = ray + self.sun
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        # Actual parked attitude is unknown. A distinct withdrawn pose is used
        # only to identify inactive units visually; it has zero optical power.
        normals[~on] = [0.0, 0.0, 1.0]
        return dict(
            record=f,
            mask=on,
            pose=pose,
            normals=normals,
            aims=aims,
            tau=tau,
            dni=tau * self.data["cfg"]["dni"],
            fd=fd,
            L=limit,
            check=limit * self.data["check"],
            margin=limit * self.data["check"] - fd,
        )
