"""Small fail-closed contract tests for the V5 real-time boundary."""

from __future__ import annotations

import json
import time

import pytest

from cspaps.hami_v5.contract import FileFeed, file_frame, iso, parse_summary, strict_json
from cspaps.hami_v5.journal import summarize
from cspaps.hami_v5.runtime import Monitor


def summary(*, ts=None, quality="good", action=None):
    return {
        "source": "test",
        "ts": ts or iso(time.time()),
        "quality": quality,
        "powerMW": 325.82,
        "mirrors": 13731,
        "aFlow": 426.8,
        "bFlow": 426.8,
        "aTemp": 550.64,
        "bTemp": 538.92,
        **({"action": action} if action is not None else {}),
    }


def test_strict_json_rejects_nonfinite_and_duplicate_fields():
    with pytest.raises(ValueError, match="非有限"):
        strict_json('{"x":NaN}')
    with pytest.raises(ValueError, match="字段重复"):
        strict_json('{"x":1,"x":2}')


def test_read_only_feed_keeps_duplicates_out_of_the_sequence(tmp_path):
    path = tmp_path / "sample.json"
    now = time.time()
    path.write_text(json.dumps(summary(ts=iso(now)), ensure_ascii=False), encoding="utf-8")
    feed = FileFeed(path)
    assert feed.poll(now, 10.0)["seq"] == 1
    assert feed.poll(now + 0.2, 10.2) is None
    assert feed.status(now + 0.2, 10.2)["counts"]["duplicate"] == 1

    conflict = summary(ts=iso(now), quality="bad")
    path.write_text(json.dumps(conflict), encoding="utf-8")
    assert feed.poll(now + 0.4, 10.4) is None
    assert feed.status(now + 0.4, 10.4)["state"] == "conflict"


def test_read_only_feed_expires_without_reusing_a_good_assessment(tmp_path):
    path = tmp_path / "sample.json"
    now = time.time()
    path.write_text(json.dumps(summary(ts=iso(now))), encoding="utf-8")
    feed = FileFeed(path)
    value = feed.poll(now, 0.0)
    assert file_frame(value, feed.status(now, 0.0))["quality"] == "good"
    stale = feed.status(now + 5.1, 5.1)
    assert stale["state"] == "stale"
    assert "超过 5 秒" in stale["reason"]
    assert file_frame(value, stale)["assessment"]["state"] == "invalid"


def test_action_summary_does_not_call_missing_or_rejected_complete():
    events = [
        {"id": "A1", "source": "virtual", "session": "S", "stage": "request", "count": 12,
         "mirrors": [1, 2, 3], "kind": "off", "origin": "virtual-feedback"},
        {"id": "A1", "source": "virtual", "session": "S", "stage": "ack", "count": 10,
         "mirrors": [1, 2], "kind": "off"},
        {"id": "A1", "source": "virtual", "session": "S", "stage": "position", "count": 2,
         "mirrors": [1, 2], "kind": "off"},
        {"id": "A1", "source": "virtual", "session": "S", "stage": "missing", "count": 2,
         "mirrors": [2, 3], "kind": "off"},
        {"id": "A1", "source": "virtual", "session": "S", "stage": "rejected", "count": 1,
         "mirrors": [3], "kind": "off"},
    ]
    result = summarize(events)
    assert result["state"] == "exception"
    assert result["complete"] is False
    assert result["counts"]["missing"] == 2
    assert result["counts"]["rejected"] == 1


def test_current_is_readable_during_the_short_day_switch_gap(tmp_path):
    monitor = Monitor(tmp_path / "runtime")
    try:
        monitor.v_status = "good"
        monitor.frame_mono = time.monotonic()
        value = monitor.current("virtual")
        assert value["quality"] == "good"
        assert value["assessment"]["state"] == "invalid"
        assert "预测" in value["assessment"]["reason"]
    finally:
        monitor.executor.shutdown(wait=True, cancel_futures=True)
        monitor.day_loader.shutdown(wait=True, cancel_futures=True)
        monitor.journal.close()
