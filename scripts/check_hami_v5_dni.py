#!/usr/bin/env python3
"""Check a running console without changing its weather, controls or jobs.

The one POST previews an AFD curve in memory. No control/submit endpoint is used.
The footprint calculation below is independent of both the optical kernel and UI.
"""
from __future__ import annotations

import argparse
from base64 import b64decode
from datetime import datetime, timezone
import json
from pathlib import Path
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

DEFAULT = Path("results/hami_v5/acceptance/dni-acceptance.json")


def unpack(text, dtype):
    return np.frombuffer(b64decode(text, validate=True), dtype=dtype)


def grid(g):
    n = g["size"]
    assert g["unit"] == "W/m²" and g["northUp"] and g["step"] * (n - 1) == 2000
    assert g["bounds"] == [-1000, -620, 1000, 1380]
    if "constant" in g:
        assert "raster" not in g
        return np.full((n, n), g["constant"])
    return unpack(g["raster"], "<u2").reshape(n, n) * g["scale"]


def sky(x, y, clouds, phase):
    def shade(cells):
        out = np.ones(x.shape)
        for east, north, radius, depth in cells:
            w = np.clip((radius - np.hypot(x - east, y - north)) / (.32 * radius), 0., 1.)
            out *= 1 - depth * w ** 2 * (3 - 2 * w)
        return out
    a, b = map(shade, clouds)
    return a + phase * (b - a)


def verify(f, layout, tile=None):
    assert f["layout"] == layout["id"]
    g = f["ground"]
    assert g["size"] == 201 and g["step"] == 10
    E, N = np.meshgrid(np.arange(-1000, 1001, 10), np.arange(1380, -621, -10))
    values = grid(g)
    err = float(np.max(np.abs(values - g["clear"] * sky(E, N, f["clouds"], f["phase"]))))
    assert err <= .050001
    x, y, _ = unpack(layout["xyz"], "<f8").reshape(-1, 3).T
    tr = sky(x, y, f["clouds"], f["phase"])
    on = unpack(f["on"], "u1").astype(bool)
    sector = unpack(layout["sectors"], "u1")
    np.testing.assert_allclose(unpack(f["trans"], "<f4"), tr, rtol=0, atol=6.e-8)
    assert len(on) == len(tr) == g["count"] == len(layout["kks"]) == 14500
    assert g["shadeBelow"] == .95
    masked = (tr < g["shadeBelow"]) & (g["clear"] > 0)
    assert g["shaded"] == masked.sum() and g["shadedActive"] == (masked & on).sum()
    dni = g["clear"] * tr
    np.testing.assert_allclose([dni.min(), dni.mean(), dni.max()], [g["minimum"], g["mean"], g["maximum"]], atol=1.e-4)
    np.testing.assert_allclose([dni[sector == i].mean() for i in range(16)], g["sectorMean"], atol=1.e-4)
    np.testing.assert_array_equal(np.bincount(sector), g["sectorCount"])
    if tile is not None:
        np.testing.assert_array_equal(values[::4, ::4], grid(tile))
        assert abs(g["mean"] - tile["mean"]) < 1.e-6
    return dict(kind=f["kind"], at=f.get("at", f.get("simAt")), offset=f.get("offset"), mean=g["mean"],
                minimum=g["minimum"], shaded=g["shaded"], underCloudActive=g["shadedActive"],
                online=int(on.sum()), lowSector=layout["panels"][np.argmin(g["sectorMean"])],
                lowSectorMean=min(g["sectorMean"]), maxRasterError=err)


def verify_forecast(get, live, layout, *, wait_seconds=35., offset_subset=None):
    """Verify one complete issue. Never join previews from different releases."""
    deadline = monotonic() + wait_seconds
    source = live
    while True:
        assert source["session"] == live["session"] and source["quality"] == "good"
        p = source["assessment"]
        offsets = [0, 30, 60, 120, 180]
        if source["current"]["state"] == "standby":
            assert not p.get("forecastId")
            return dict(standby=True, forecast=[])
        if "hold" in p.get("branches", []):
            start = datetime.fromisoformat(p["issueSimAt"])
            assert p["previewOffsets"] == offsets
            rows = []
            try:
                for branch in p["branches"]:
                    for offset in offset_subset or offsets:
                        row = get(f'preview?id={p["forecastId"]}&offset={offset}&branch={branch}')
                        assert (row["forecastId"], row["offset"], row["branch"]) == (p["forecastId"], offset, branch)
                        assert (datetime.fromisoformat(row["simAt"]) - start).total_seconds() == offset
                        assert [x["offset"] for x in row["groundStrip"]] == offsets
                        tile = row["groundStrip"][offsets.index(offset)]
                        assert tile["simAt"] == row["simAt"]
                        rows.append(dict(verify(row, layout, tile), branch=branch))
                return dict(forecastId=p["forecastId"], forecast=rows)
            except HTTPError as err:
                if err.code != 409 or monotonic() >= deadline:
                    raise
                # Only a changed publication explains a rejected old frame.
                source = get("current?source=virtual")
                if source["assessment"].get("forecastId") == p["forecastId"]:
                    raise
                continue
        if monotonic() >= deadline:
            raise AssertionError(p.get("reason", "No rolling assessment"))
        sleep(.25)
        source = get("current?source=virtual")


def check(port, clip_id=None):
    prefix = f"http://127.0.0.1:{port}/api/v5/"

    def get(path):
        with urlopen(prefix + path, timeout=20) as handle:
            return json.load(handle)

    def preview(request):
        obj = Request(prefix + "afd/preview", data=json.dumps(request).encode(),
                      headers={"Content-Type": "application/json", "X-Hami-Console": get("config")["token"]})
        with urlopen(obj, timeout=10) as handle:
            return json.load(handle)

    live = get("current?source=virtual")
    assert live["quality"] == "good" and type(live["current"]["afdValid"]) is bool
    scene = get("scene?id=" + live["scene"]["id"])
    layout = get("layout")
    current = verify(scene, layout)
    assert live["seq"] == scene["seq"] and live["simAt"] == scene["simAt"]
    assert live["metrics"]["mirrors"] == current["online"] and live["metrics"]["shaded"] == current["underCloudActive"]
    assert abs(live["metrics"]["dni"] - current["mean"]) < 1.e-6
    result = dict(checked=datetime.now(timezone.utc).isoformat(), port=port, weather=live["weather"]["name"],
                  session=live["session"], seq=live["seq"], current=current, forecast=[], cases={}, examples={},
                  limits="Simulated DNI and AFD. Read-only acceptance. No device connection.")
    result.update(verify_forecast(get, live, layout))
    if clip_id:
        meta = get("clips/" + clip_id)
        result["recorded"] = [verify(get(f"clips/{clip_id}/frame?time={t}"), meta["geometry"])
                              for t in sorted({0, meta["end"]//2, meta["end"]})]

    book = get("afd/options")
    assert [len(book[x]) for x in ["levels", "profiles", "modifiers", "panels", "paths"]] == [5, 5, 4, 16, 2]
    groups = get("cases")["examples"]
    assert len(groups["weather"]) == len(groups["limits"]) == 6
    examples = {v["id"]: v for rows in groups.values() for v in rows}
    assert len(examples) == 11
    for name in ("B", "EARLY", "M", "A", "T", "G", *examples):
        detail = get("cases/" + name)
        tiles = detail["groundStrip"]
        history = detail["groundHistory"]
        times = history["time"]
        means = unpack(history["sectorMean"], "<f4").reshape(16, len(times))
        assert history["names"] == detail["geometry"]["panels"] and np.all(np.diff(times) > 0)
        assert (times[0], times[-1]) == (detail["start"], detail["end"])
        line = get(f"cases/{name}/timeline?branch=aps")["rows"]
        by_time = {r["t"]: r["dni"] for r in line}
        np.testing.assert_array_equal(sorted(by_time), times)
        report = dict(run=detail["run"], scenario=detail["scenario"], frames=len(times), checked=[])
        result["examples" if name in examples else "cases"][name] = report
        validate = {min(tiles, key=lambda p:p["mean"])["at"]}
        if name == "B":
            validate.update([75, 83, 104, 108, 112, 158])
        if name == "M":
            validate.add(142.28125)
        if name == "EARLY":
            validate.update([105, 106, 157, 158])
            assert detail["operation"]["early"] == 6
        for t in sorted(validate):
            f = get(f"cases/{name}/frame?branch=aps&time={t}")
            item = verify(f, detail["geometry"], next((x for x in tiles if x["at"] == t), None))
            assert item["at"] == t and abs(item["mean"] - by_time[t]) < 1.e-6
            np.testing.assert_allclose(means[:, times.index(t)], f["ground"]["sectorMean"], atol=.0001)
            report["checked"].append(item)
            if name == "B" and t in (83, 112):
                policies = {}
                for branch in ("hold", "conservative", "aps"):
                    other = get(f"cases/B/frame?branch={branch}&time={t}")
                    assert other["at"] == t and other["trans"] == f["trans"]
                    np.testing.assert_array_equal(grid(other["ground"]), grid(f["ground"]))
                    policies[branch] = dict(online=other["online"], margin=other["minMargin"],
                                            cell=other["point"]["position"]["cell"], pointMargin=other["point"]["margin"])
                item["strategies"] = policies
                if t == 83:
                    before = get("cases/B/frame?branch=aps&side=before&time=83")
                    assert before["trans"] == f["trans"] and before["online"] - f["online"] == 125
                    assert before["fd"] != f["fd"]
                else:
                    assert len({v["cell"] for v in policies.values()}) == 1 and policies["hold"]["cell"] == 43032
                    assert policies["hold"]["pointMargin"] < 0 < policies["aps"]["pointMargin"]
                    p = preview(dict(cfg=detail["afd"], panel="E1", state=f["panelState"]["E1"], u=.5))["sample"]
                    np.testing.assert_allclose([p[k] for k in ("limit", "check", "work")],
                                               [986.6532077, 937.3205474, 925.4807089])
                    result["afd"] = p
        if name in examples:
            summary = {r["code"]: r for r in detail["branches"]}
            aps, baseline = summary["aps"], summary["conservative"]
            gain = aps["energy"] - baseline["energy"] if aps["passed"] and baseline["passed"] else None
            assert examples[name]["gain"] == gain
            report["gainMWh"] = gain
    after = get("current?source=virtual")
    assert after["session"] == live["session"] and after["quality"] == "good" and after["seq"] >= live["seq"]
    result["finalSeq"] = after["seq"]
    result["passed"] = True
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--clip")
    parser.add_argument("--out", type=Path, default=DEFAULT)
    args = parser.parse_args()
    data = check(args.port, args.clip)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(data["current"], "previews", len(data["forecast"]), "cases", len(data["cases"]), "examples",
          len(data["examples"]), "clip frames", len(data.get("recorded", [])), "passed", data["passed"])
