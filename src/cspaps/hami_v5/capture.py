"""Bounded virtual snapshot ring and immutable, operator-selected replays."""

from __future__ import annotations

import re
import shutil
import threading
import uuid
from collections import deque
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..hami_v4.resources import ensure_capacity
from ..hami_v4.spec import clean, read, write
from . import NOTICE
from .replay import FIELDS, GEOMETRY, MAX_FRAMES, SCHEMA, file_hash, read_capture
from .terrain import TERRAIN

RECENT = 360
CAPTURE_ID = re.compile(r"V5C-[a-f0-9]{16}")


class Capture:
    def __init__(self, runtime, journal):
        self.root = Path(runtime) / "clips"
        self.root.mkdir(parents=True, exist_ok=True)
        self.journal = journal
        self.recent = deque(maxlen=RECENT)
        self.lock = threading.Lock()
        self.save_lock = threading.Lock()

    def stage(self, model, frame, optics, afd, temp, flow, valid):
        g = model.geometry()
        r = dict(session=frame["session"], seq=frame["seq"], sampledAt=frame["sampledAt"],
                 simAt=frame["simAt"], simSecond=frame["simSecond"], scene=frame["scene"]["id"],
                 quality=frame["quality"], online=frame["metrics"]["mirrors"], plan=optics.ctrl.id,
                 mw=frame["metrics"]["powerMW"], fd=frame["current"]["peakFD"], left=frame["metrics"]["margin"],
                 left_panel=frame["current"]["panel"], outlet=frame["metrics"]["outletC"], valid=valid,
                 weather=frame["weather"], temp=temp.tolist(), flow=flow.tolist(), factor=model.factor(temp, flow)[0].tolist())
        fields = dict(on=optics.ctrl.on, pose=optics.ctrl.pose, fd=optics.q[0].reshape(g["grid"]),
                      afd=afd.reshape(g["grid"]), trans=optics.transmission.astype("<f4"),
                      sun=optics.vector, dni=optics.dni, power=optics.photons.power.astype("<f4"),
                      sigma=optics.photons.sigma.astype("<f4"))
        # The writer replaces model arrays each step. Keep references to those
        # immutable observations and avoid compression on the sampling thread.
        with self.lock:
            self.recent.append((r, fields, g, (optics.clouds, optics.fraction),
                                {"id": model.sc.id, "code": model.sc.code}))

    def window(self, session):
        with self.lock:
            rows = [r for r, *_ in self.recent if r["session"] == session]
        if not rows:
            return dict(session=session, first=None, last=None, length=0, maxSeconds=MAX_FRAMES-1)
        tail = rows[-1]
        head = tail
        for r in reversed(rows[:-1]):
            if r["seq"] + 1 != head["seq"] or r["simSecond"] + 1. != head["simSecond"]:
                break
            head = r
        def brief(r):
            return {key: r[key] for key in ("seq", "simAt", "simSecond", "sampledAt")}
        return dict(session=session, first=brief(head), last=brief(tail),
                    length=tail["seq"]-head["seq"]+1, maxSeconds=MAX_FRAMES-1)

    def folder(self, identifier):
        if not isinstance(identifier, str) or not CAPTURE_ID.fullmatch(identifier):
            raise ValueError("虚拟片段编号无效")
        folder = self.root / identifier
        if not (folder / "manifest.json").is_file():
            raise FileNotFoundError("未找到已封存虚拟片段")
        return folder

    def listing(self):
        entries = []
        for folder in sorted(self.root.glob("V5C-*"), key=lambda p: p.stat().st_mtime, reverse=True)[:30]:
            if not (folder / "manifest.json").is_file():
                continue
            m = read(folder / "manifest.json")
            if m["id"] == folder.name and m["schema"] == SCHEMA:
                entries.append(m)
        return entries

    @lru_cache(maxsize=2)
    def scene(self, identifier):
        return read_capture(self.folder(identifier), identifier)

    def info(self, identifier):
        s = self.scene(identifier)
        d = s.data
        g = {k: d[k] for k in GEOMETRY if k != "id"}
        g.update(id=d["layoutId"], layoutId=d["layoutId"], sectorNames=d["panels"])
        if d["terrainSha"]:
            g["farTerrain"] = dict(read(self.folder(identifier) / "terrain.json"), sha=d["terrainSha"])
        return dict(**read(self.folder(identifier) / "manifest.json"),
                    start=0, end=d["end"], geometry=g, scenario=d["scenario"]["code"],
                    branches=[dict(code="recorded", label="虚拟实时采样")], events=d["events"],
                    notice=d["notice"])

    def save(self, request):
        if (not isinstance(request, dict) or set(request) != {"session", "endSeq", "duration"}
            or not isinstance(request["session"], str) or type(request["endSeq"]) is not int
            or type(request["duration"]) is not int or not 1 <= request["duration"] < MAX_FRAMES):
            raise ValueError("请选择 1 至 60 秒的同会话虚拟采样")
        session, end, length = request["session"], request["endSeq"], request["duration"]
        if not self.save_lock.acquire(blocking=False):
            raise ValueError("上一个片段正在封存，请稍候")
        scratch = None
        try:
            with self.lock:
                rows = [v for v in self.recent if v[0]["session"] == session and end-length <= v[0]["seq"] <= end]
            if (len(rows) != length+1
                or any(b[0]["simSecond"] - a[0]["simSecond"] != 1. or b[0]["seq"] != a[0]["seq"]+1
                       or b[2]["id"] != a[2]["id"] for a, b in zip(rows, rows[1:]))):
                raise ValueError("所选片段已过保留窗口、跨日计划或含有断流，请改选连续采样区间")
            ensure_capacity(self.root, .2)
            identifier = "V5C-" + uuid.uuid4().hex[:16]
            scratch = self.root / ("." + identifier)
            scratch.mkdir()
            result = self._seal(scratch, identifier, rows)
            scratch.rename(self.root / identifier)
            scratch = None
            return result
        finally:
            if scratch and scratch.is_dir():
                shutil.rmtree(scratch)
            self.save_lock.release()

    def _seal(self, scratch, identifier, rows):
        first, last = rows[0][0], rows[-1][0]
        geometry, scenario = rows[0][2], rows[0][4]
        records = [dict(row, action=i, t=i, phase=i) for i, (row, *_) in enumerate(rows)]
        optics = {k: np.asarray([f[k] for _, f, *_ in rows]) for k in FIELDS}
        np.savez(scratch / "frames.npz", **optics)
        weights = [[pair, frac] for _, _, _, (pair, frac), _ in rows]
        # Shot guidance uses approximate volume centres. Surface shading and
        # direct transmittance re-use the actual two footprints and their weight.
        clouds = [[(1-u)*np.asarray(a)+u*np.asarray(b) for a,b in zip(*pair)] for pair,u in weights]
        events = self.journal.capture_events(
            first["session"], datetime.fromisoformat(first["sampledAt"]).timestamp(),
            datetime.fromisoformat(last["sampledAt"]).timestamp(), first["simSecond"], last["simSecond"])
        fields = file_hash(scratch / "frames.npz")
        dem = (geometry.get("farTerrain") or {}).get("sha")
        if dem:
            shutil.copyfile(TERRAIN, scratch / "terrain.json")
            if file_hash(scratch / "terrain.json") != dem:
                raise ValueError("远景资源已变化，请在统一地形版本下重新封存")
        title = "虚拟实时 · " + first["simAt"][11:19] + " 至 " + last["simAt"][11:19]
        duration = len(rows)-1
        data = dict({k: geometry[k] for k in GEOMETRY if k != "id"}, id=identifier,
                    version=SCHEMA, source="virtual", origin="虚拟实时封存", notice=NOTICE,
                    cfg=dict(time=first["simAt"], dni=float(optics["dni"][0])), scenario=scenario,
                    layoutId=geometry["id"], terrainSha=dem, session=first["session"],
                    firstSeq=first["seq"], start=0, end=duration, events=events, fields=fields,
                    clouds=clouds, weatherStates=weights, edge=.32,
                    controls={str(i): {"count": r["online"], "plan": r["plan"]} for i, r in enumerate(records)},
                    branches={"recorded": {"frames": records, "commands": [], "decisions": [], "summary": {"title": title}}})
        write(scratch / "scene.json", clean(data))
        manifest = dict(schema=SCHEMA, id=identifier, sha=file_hash(scratch / "scene.json"), fields=fields, terrain=dem,
                        source="virtual", session=first["session"], firstSeq=first["seq"], lastSeq=last["seq"],
                        firstSimAt=first["simAt"], lastSimAt=last["simAt"], duration=duration, frames=len(rows),
                        title=title, eventCount=len(events))
        write(scratch / "manifest.json", manifest)
        # Never publish an inconsistent archive under a public ID.
        read_capture(scratch, identifier, manifest["sha"])
        return manifest
