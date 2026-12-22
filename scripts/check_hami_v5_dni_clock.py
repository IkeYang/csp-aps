#!/usr/bin/env python3
"""Verify forecast valid times against later samples of an unchanged virtual cloud.

Read only. This is a deterministic clock and geometry test, not a meteorological
skill score. Run while a custom moving cloud crosses the virtual field.
"""
import argparse
from collections import deque
from datetime import datetime
import json
from pathlib import Path
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np

from check_hami_v5_dni import grid, unpack, verify


def sample(raw, layout, tile=None):
    observed = verify(raw, layout, tile)
    dni = raw["ground"]
    return dict(observed=observed, grid=grid(dni), sectors=np.array(dni["sectorMean"]),
                mirrors=unpack(raw["trans"], "<f4").astype(float) * dni["clear"],
                valid=raw["simAt"], summary=dni["mean"], shaded=dni["shaded"], scene=raw["id"])


def compare(offset, prediction, actual):
    assert prediction["valid"] == actual["valid"], "The forecast must match the exact observation time"
    errors = {key: float(np.max(np.abs(actual[key] - prediction[key])))
              for key in ("grid", "mirrors", "sectors", "summary")}
    assert max(errors.values()) < 1.e-6, errors
    assert actual["shaded"] == prediction["shaded"]
    return dict(offset=offset, simAt=actual["valid"], prediction=prediction["scene"], observation=actual["scene"],
                maxAbsoluteErrorWm2=errors, mean=actual["summary"], shaded=actual["shaded"],
                sectors=actual["sectors"].tolist(), lowestSector=actual["observed"]["lowSector"])


def check(port, wait):
    def get(path):
        with urlopen(f"http://127.0.0.1:{port}/api/v5/{path}", timeout=8) as response:
            return json.load(response)

    layout, status = get("layout"), get("status")
    session = status["virtual"]["session"]
    pending = deque(maxlen=22)
    start = monotonic()
    targets = [0, 30, 60, 120, 180]
    publication, observations, previous = None, [], 0
    while True:
        if monotonic() - start > wait + 190:
            raise TimeoutError("No matching virtual samples arrived")
        current = get("current?source=virtual")
        assert current["quality"] == "good" and current["session"] == session
        if publication is None and monotonic() - start > wait:
            raise TimeoutError("No complete custom-cloud forecast. Start with a moving virtual cloud")
        if current["seq"] == previous or current["weather"]["name"] != "custom":
            sleep(.25)
            continue
        previous = current["seq"]
        row = get("scene?id=" + current["scene"]["id"])
        assert row["simAt"] == current["simAt"] and row["seq"] == previous and row["layout"] == layout["id"]
        actual = sample(row, layout)
        if publication is None:
            pending.append(actual)
            info = current["assessment"]
            if "hold" not in info.get("branches", []):
                continue
            first = next((p for p in pending if p["valid"] == info["issueSimAt"]), None)
            if first is None or first["shaded"] == 0:
                continue
            ident = info["forecastId"]
            expected = {}
            try:
                for j, offset in enumerate(targets):
                    raw = get(f"preview?id={ident}&offset={offset}&branch=hold")
                    assert raw["layout"] == layout["id"] and raw["forecastId"] == ident
                    assert raw["offset"] == offset and raw["branch"] == "hold"
                    dt = datetime.fromisoformat(raw["simAt"]) - datetime.fromisoformat(first["valid"])
                    assert dt.total_seconds() == offset
                    tile = raw["groundStrip"][j]
                    assert tile["simAt"] == raw["simAt"] and tile["offset"] == offset
                    expected[offset] = sample(raw, layout, tile)
            except HTTPError as exc:
                if exc.code != 409 or get("current")["assessment"].get("forecastId") == ident:
                    raise
                continue
            publication = ident
            observations.append(compare(0, expected[0], first))
            print("Saved", ident, first["valid"], flush=True)
            continue
        offset = targets[len(observations)]
        if actual["valid"] < expected[offset]["valid"]:
            continue
        observations.append(compare(offset, expected[offset], actual))
        print("Matched", offset, actual["valid"], actual["summary"], flush=True)
        if offset == targets[-1]:
            break
    counters = get("status")["counters"]
    gains = {k: v-status["counters"].get(k, 0) for k, v in counters.items()}
    assert gains.get("missedTicks", 0) == gains.get("tickErrors", 0) == 0
    assert np.ptp([r["sectors"] for r in observations], axis=0).max() > 1., "Cloud did not move across the field"
    return dict(passed=True, note="Deterministic virtual weather only. No claim about field forecasting accuracy.",
                session=session, forecastId=publication, measurements=observations, counters=gains,
                optics=status["optics"], elapsedSeconds=monotonic()-start, mirrors=len(layout["kks"]),
                gridNodes=actual["grid"].size, sectors=layout["panels"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--wait", type=float, default=180., help="Seconds to wait for an eligible forecast")
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    result = check(options.port, options.wait)
    options.out.parent.mkdir(parents=True, exist_ok=True)
    options.out.write_text(json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False)+"\n", encoding="utf-8")
