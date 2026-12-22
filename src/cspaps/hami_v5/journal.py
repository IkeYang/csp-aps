"""Durable UTC samples and independently observed action evidence."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from .contract import iso

DB = """
CREATE TABLE IF NOT EXISTS samples (
    source TEXT NOT NULL, session TEXT NOT NULL, seq INTEGER NOT NULL,
    received REAL NOT NULL, payload TEXT NOT NULL,
    PRIMARY KEY(source, session, seq)
);
CREATE INDEX IF NOT EXISTS sample_time ON samples(source, received DESC);
CREATE TABLE IF NOT EXISTS evidence (
    serial INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL, session TEXT NOT NULL, batch TEXT NOT NULL,
    stage TEXT NOT NULL, segment TEXT NOT NULL, received REAL NOT NULL, payload TEXT NOT NULL,
    UNIQUE(source, session, batch, stage, segment)
);
CREATE INDEX IF NOT EXISTS event_time ON evidence(source, received DESC);
CREATE TABLE IF NOT EXISTS notices (
    serial INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL, session TEXT NOT NULL, received REAL NOT NULL, payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS notice_time ON notices(source, received DESC);
CREATE TABLE IF NOT EXISTS forecasts (
    id TEXT PRIMARY KEY, session TEXT NOT NULL, received REAL NOT NULL, payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS forecast_time ON forecasts(received DESC);
"""
STAGES = ("suggested", "request", "ack", "moving", "position", "effect_verified", "salt_recovered",
          "reported_effect", "missing", "rejected", "effect_failed", "cancelled", "unobserved", "observation_stopped")


def raw(obj):
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def compact(frame):
    return {k: frame[k] for k in (
        "schema", "source", "provenance", "session", "seq", "sampledAt", "receivedAt", "simAt",
        "simSecond", "quality", "metrics", "salt", "plan"
    )}


class Journal:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.path, timeout=4.0, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("PRAGMA busy_timeout=4000")
        self.db.executescript(DB)

    def sample(self, frame, now):
        with self.lock, self.db:
            self.db.execute("INSERT OR IGNORE INTO samples VALUES (?,?,?,?,?)",
                            (frame["source"], frame["session"], frame["seq"], now, raw(compact(frame))))

    def notice(self, source, session, now, state, reason, sim=None, **metadata):
        data = dict(source=source, session=session, at=iso(now), simSecond=sim, state=state, reason=reason, **metadata)
        with self.lock, self.db:
            self.db.execute("INSERT INTO notices(source, session, received, payload) VALUES (?,?,?,?)",
                            (source, session, now, raw(data)))

    def forecast(self, value, now):
        with self.lock, self.db:
            self.db.execute("INSERT OR IGNORE INTO forecasts VALUES(?,?,?,?)",
                            (value["id"], value["session"], now, raw(value)))

    def evidence(self, *, source, session, batch, stage, segment, now, count, **details):
        if stage not in STAGES or type(count) is not int or count < 0:
            raise ValueError("动作阶段或镜数无效")
        value = dict(source=source, session=session, id=batch, stage=stage, count=count,
                     at=iso(now), segment=segment, **details)
        with self.lock, self.db:
            result = self.db.execute(
                "INSERT OR IGNORE INTO evidence(source,session,batch,stage,segment,received,payload) "
                "VALUES(?,?,?,?,?,?,?)", (source, session, batch, stage, segment, now, raw(value)))
            return bool(result.rowcount)

    def history(self, source, session, n, *, trend=False):
        with self.lock:
            rows = self.db.execute(
                "SELECT payload FROM samples WHERE source=? AND session=? ORDER BY seq DESC LIMIT ?",
                (source, session, max(1, min(n, 3600)))).fetchall()
        data = [json.loads(p) for (p,) in reversed(rows)]
        if trend:
            for item in data:
                item.pop("plan", None)
                for branch in item["salt"]:
                    branch.pop("panels", None)
        return data

    def log(self, source, session, n=120):
        with self.lock:
            return [json.loads(p) for (p,) in self.db.execute(
                "SELECT payload FROM notices WHERE source=? AND session=? ORDER BY serial DESC LIMIT ?",
                (source, session, max(1, min(n, 300)))).fetchall()]

    def batches(self, source, session=None, limit=30):
        # Return whole batches selected by their most recent event. A stage
        # must never vanish because its timestamp passed the event list cutoff.
        with self.lock:
            where, args = "source=?", [source]
            if session is not None:
                where += " AND session=?"
                args.append(session)
            batches = self.db.execute(
                "SELECT session,batch,max(serial) FROM evidence WHERE " + where
                + " GROUP BY session,batch ORDER BY max(serial) DESC LIMIT ?", (*args, limit)).fetchall()
            return [summarize([json.loads(p) for (p,) in self.db.execute(
                "SELECT payload FROM evidence WHERE source=? AND session=? AND batch=? ORDER BY serial",
                (source, group, name)).fetchall()]) for group, name, _ in batches]

    def capture_events(self, session, start, stop, sim_start, sim_stop):
        with self.lock:
            records = self.db.execute(
                "SELECT payload FROM evidence WHERE source='virtual' AND session=? "
                "AND received BETWEEN ? AND ? ORDER BY serial",
                (session, start - .002, stop + 1.0)).fetchall()
        rows = (json.loads(p) for (p,) in records)
        return [r for r in rows if r.get("simSecond") is not None and sim_start <= r["simSecond"] <= sim_stop]

    def prune(self, cutoff):
        with self.lock, self.db:
            for name in ("samples", "notices", "forecasts"):
                self.db.execute(f"DELETE FROM {name} WHERE received<?", (cutoff,))
            # Preserve all evidence of any action with a recent update.
            self.db.execute("DELETE FROM evidence WHERE (source,session,batch) IN "
                            "(SELECT source,session,batch FROM evidence GROUP BY source,session,batch "
                            "HAVING max(received)<?)", (cutoff,))

    def close(self):
        with self.lock:
            self.db.close()


def summarize(events):
    started = events[0]
    request = next((e for e in events if e["stage"] == "request"), started)
    counts, mirrors = {}, {}
    for stage in STAGES:
        entries = [v for v in events if v["stage"] == stage]
        if entries:
            ids = set().union(*(e.get("mirrors", []) for e in entries))
            counts[stage] = len(ids) if ids else max(e["count"] for e in entries)
            if ids:
                mirrors[stage] = sorted(ids)
    n, ack, done, proof = (counts.get(name, 0) for name in ("request", "ack", "position", "effect_verified"))
    # Only the internally modeled path carries per-mirror evidence of effect.
    common = set(mirrors.get("request", []))
    verified = bool(started["source"] == "virtual" and n and common and len(common) == request["count"] and all(
        common.issubset(mirrors.get(s, [])) for s in ("ack", "position", "effect_verified")
    ) and not any(counts.get(k) for k in ("rejected", "missing", "cancelled", "effect_failed", "unobserved")))
    complete = verified and not counts.get("observation_stopped") and common.issubset(mirrors.get("salt_recovered", []))
    if counts.get("cancelled"):
        state = "cancelled"
    elif any(counts.get(k) for k in ("missing", "rejected", "effect_failed", "unobserved", "observation_stopped")):
        state = "exception"
    elif complete:
        state = "complete"
    elif verified:
        state = "effects-verified"
    elif proof or counts.get("reported_effect"):
        state = "effect-report"
    elif done:
        state = "position"
    elif counts.get("moving"):
        state = "moving"
    elif ack:
        state = "ack"
    else:
        state = started["stage"]
    return dict(id=started["id"], source=started["source"], session=started["session"],
                kind=request.get("kind"), panel=request.get("panel"), origin=request.get("origin"),
                forecast=(request.get("detail") or {}).get("forecast"),
                state=state, complete=complete, counts=counts, mirrors=mirrors, events=events)



def export_commands(batches, *, mirror=None, stage=None, kind=None):
    """CSV is an evidence report only, no device protocol or inferred ACKs."""
    import csv
    import io
    stream=io.StringIO()
    writer=csv.writer(stream)
    writer.writerow(("schema","session","request","day","input","scenario","mirror_id","source_plan",
                     "requested_plan","action","azimuth_deg","z_m","requested_s","start_s","scheduled_s",
                     "observed_position_s","acked","position","optical_review","sustained_salt","batch_complete","kks","missing","rejected","unobserved","effect_failed","observation_stopped"))
    for batch in batches:
        if batch["source"]!="virtual":
            raise ValueError("只读汇总缺逐镜指令与姿态，不能导出动作清单")
        if kind and kind!=batch["kind"]:
            continue
        request=next((x for x in batch["events"] if x["stage"]=="request"),None)
        if not request:
            continue
        detail=request.get("detail") or {}
        stamp=detail.get("version") or {}
        ids=stamp.get("mirrorIds")
        if not ids or len(ids)!=len(detail.get("changes",())):
            raise ValueError("历史批次未记录逐镜身份，不可根据当前镜表补写")
        states={k:set(v) for k,v in batch["mirrors"].items()}
        arrivals={i:e["simSecond"] for e in batch["events"] if e["stage"]=="position" for i in e["mirrors"]}
        labels=stamp.get("kks") or [""]*len(ids)
        if len(labels)!=len(ids):
            raise ValueError("批次证据身份数量不符")
        for code,mid,(i,on,_,_,target,az,z) in zip(labels,ids,detail["changes"]):
            if (mirror and mirror not in (str(mid),code)) or (stage and i not in states.get(stage,())):
                continue
            operation=("改瞄" if on else "投光") if target else "撤镜"
            writer.writerow((stamp["schema"],batch["session"],batch["id"],stamp["day"],stamp["inputId"],
                             stamp["scenario"],mid,request["previousPlan"],request["targetPlan"],operation,
                             az if target else None,z if target else None,stamp["requested"],stamp["start"],
                             stamp["scheduled"],arrivals.get(i),*(i in states.get(k,()) for k in
                             ("ack","position","effect_verified","salt_recovered")),batch["complete"],code,
                             *(i in states.get(k,()) for k in ("missing","rejected","unobserved","effect_failed",
                                                                  "observation_stopped"))))
    return stream.getvalue().encode("utf-8-sig")
