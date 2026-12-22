"""The independent source clock and fail-closed boundary for the read-only feed."""

from __future__ import annotations

import json
import math
import os
import re
import stat
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from . import FRAME_SCHEMA

FRESH_SECONDS = 5.0
MAX_INPUT = 256 * 1024
TS = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(Z|[+-]\d{2}:\d{2})")
ACTION_ID = re.compile(r"[a-zA-Z0-9_-]{1,32}")
PANEL = re.compile(r"[EW][1-8]")
STAGES = {
    "requested": "request",
    "ack": "ack",
    "moving": "moving",
    "position": "position",
    "verified": "reported_effect",
    "missing": "missing",
    "rejected": "rejected",
}
SAMPLE_VALUES = ("powerMW", "mirrors", "aFlow", "bFlow", "aTemp", "bTemp")
LIMITS = {
    "powerMW": (0, 1e6),
    "mirrors": (0, 10_000_000),
    "aFlow": (0, 1e6),
    "bFlow": (0, 1e6),
    "aTemp": (-273.15, 5000),
    "bTemp": (-273.15, 5000),
}


def iso(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def strict_json(data):
    def reject(x):
        raise ValueError("数据包含非有限数值")

    def object_pairs(pairs):
        value = {}
        for k, v in pairs:
            if k in value:
                raise ValueError("JSON 字段重复")
            value[k] = v
        return value

    try:
        return json.loads(data, parse_constant=reject, object_pairs_hook=object_pairs)
    except (UnicodeError, RecursionError, json.JSONDecodeError) as exc:
        raise ValueError("输入不是有效的 UTF-8 JSON") from exc


def timestamp(value, now):
    match = TS.fullmatch(value if isinstance(value, str) else "")
    if not match:
        raise ValueError("采样时刻须含秒和明确时区")
    offset = match[1]
    if offset != "Z" and (int(offset[1:3]) > 14 or int(offset[-2:]) > 59
                          or (offset[1:3] == "14" and offset[-2:] != "00")):
        raise ValueError("采样时刻的时区偏移无效")
    try:
        ts = datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except (ValueError, OverflowError, OSError) as exc:
        raise ValueError("采样日期无效") from exc
    if ts > now:
        raise ValueError("拒收未来采样时刻，请检查时钟")
    return ts


def parse_summary(data, now):
    obj = strict_json(data)
    if not isinstance(obj, dict):
        raise ValueError("汇总数据必须为单个对象")
    if obj.get("source") not in ("field", "test") or obj.get("quality") not in ("good", "bad"):
        raise ValueError("来源或质量标记无效")
    when = timestamp(obj.get("ts"), now)
    values = {}
    for name, (lo, hi) in LIMITS.items():
        val = obj.get(name)
        if type(val) not in (int, float) or not lo <= val <= hi or not math.isfinite(val):
            raise ValueError("汇总字段无效 · " + name)
        if name == "mirrors" and int(val) != val:
            raise ValueError("投入镜数量须为整数")
        values[name] = int(val) if name == "mirrors" else float(val)
    a = obj.get("action")
    if a is not None:
        if (not isinstance(a, dict)
            or not isinstance(a.get("id"), str) or not ACTION_ID.fullmatch(a["id"])
            or not isinstance(a.get("panel"), str) or not PANEL.fullmatch(a["panel"])
            or a.get("kind") not in ("on", "off", "aim")
            or not isinstance(a.get("state"), str) or a["state"] not in STAGES
            or type(a.get("count")) is not int or not 1 <= a["count"] <= 14500):
            raise ValueError("动作反馈字段无效")
        a = dict(id=a["id"], panel=a["panel"], kind=a["kind"], count=a["count"], stage=STAGES[a["state"]])
    return dict(source=obj["source"], sampleEpoch=when, ts=obj["ts"], quality=obj["quality"],
                values=values, action=a)


def read_bounded(path, maximum=MAX_INPUT):
    # An input path is provisioned by the service owner. Reopen each poll so
    # an atomic replacement sets a new inode. Never wait on a FIFO or device.
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(fd, "rb") as obj:
        meta = os.fstat(obj.fileno())
        if not stat.S_ISREG(meta.st_mode) or meta.st_size > maximum:
            raise ValueError("只读入口仅接受指定大小内的普通 JSON 文件")
        data = obj.read(maximum + 1)
        if len(data) > maximum:
            raise ValueError("只读数据文件过大")
    return data.decode("utf-8", errors="strict")


class FileFeed:
    """Accept monotonic, fresh summary frames, preserve rejected data separately."""

    def __init__(self, path):
        self.path = Path(path) if path else None
        self.current = None
        self.seq = 0
        self.session = "FILE-" + uuid.uuid4().hex[:12]
        self.reason = "尚未收到汇总帧" if self.path else "没有配置本地只读文件"
        self.state = "waiting" if self.path else "unavailable"
        self.metrics = Counter()
        self.gap = False
        self.identity = None

    def _reject(self, state, reason):
        self.state, self.reason, self.gap = state, reason, True
        self.metrics[state] += 1
        return None

    def poll(self, now, mono):
        if not self.path:
            return None
        try:
            value = parse_summary(read_bounded(self.path), now)
        except (OSError, ValueError) as exc:
            if isinstance(exc, OSError):
                return self._reject("missing", "本地只读文件暂时不可读")
            return self._reject("invalid", str(exc) if not isinstance(exc, UnicodeError) else "输入编码无效")
        cur = self.current
        if cur and value["sampleEpoch"] < cur["sampleEpoch"]:
            return self._reject("out_of_order", "拒收乱序帧，等待更新采样")
        if cur and value["sampleEpoch"] == cur["sampleEpoch"]:
            if any(value[k] != cur[k] for k in ("source", "quality", "values", "action")):
                return self._reject("conflict", "相同采样时刻的内容冲突")
            self.metrics["duplicate"] += 1
            return None
        if now - value["sampleEpoch"] > FRESH_SECONDS:
            return self._reject("stale", "外部采样已超过 5 秒")
        if self.identity is not None and self.identity != value["source"]:
            # Identical task IDs from test and field must never merge.
            self.session = "FILE-" + uuid.uuid4().hex[:12]
            self.seq = 0
        self.identity = value["source"]
        self.seq += 1
        self.current = dict(value, receivedEpoch=now, receivedMono=mono, seq=self.seq, session=self.session)
        self.gap = False
        self.state = "good" if value["quality"] == "good" else "bad"
        self.reason = None if self.state == "good" else "上游标记本帧质量异常"
        self.metrics[self.state] += 1
        return self.current

    def status(self, now, mono):
        cur = self.current
        age = (max(0.0, now - cur["sampleEpoch"], mono - cur["receivedMono"]) if cur else None)
        state, reason = self.state, self.reason
        if state == "good" and age > FRESH_SECONDS:
            state, reason = "stale", "外部采样已超过 5 秒"
        return dict(state=state, reason=reason, age=age, path=self.path.name if self.path else None,
                    seq=self.seq, session=self.session, counts=dict(self.metrics), declared=self.identity)


def file_frame(value, status):
    healthy = status["state"] == "good"
    values = value["values"] if healthy and value is not None else {}
    kind = value["source"] if value else None
    return dict(
        schema=FRAME_SCHEMA,
        source="file",
        provenance="file-demo" if kind == "test" else "self-reported" if kind == "field" else "none",
        session=status["session"],
        seq=value["seq"] if value else None,
        sampledAt=iso(value["sampleEpoch"]) if value else None,
        receivedAt=iso(value["receivedEpoch"]) if value else None,
        simAt=None,
        simSecond=None,
        quality=status["state"],
        qualityReason=status["reason"],
        age=status["age"],
        metrics={
            "powerMW": values.get("powerMW"), "mirrors": values.get("mirrors"),
            "margin": None,
            "outletC": max(values["aTemp"], values["bTemp"]) if values else None,
        },
        salt=[dict(branch=letter, flow=values.get(letter.lower() + "Flow"),
                   outletC=values.get(letter.lower() + "Temp"), outletPanel=panel)
              for letter, panel in (("A", "W8"), ("B", "E8"))],
        plan=None, scene=None,
        assessment={
            "state": "invalid",
            "reason": ("仅有汇总读数，缺逐镜反馈、空间 DNI、完整盐路状态和核准限值"
                       if healthy else status["reason"]),
            "forecastId": None,
        },
    )
