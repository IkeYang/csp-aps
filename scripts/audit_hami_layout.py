#!/usr/bin/env python3
"""Read-only Hami workbook/CAD audit, independent of adapt_hami's XML reader.

Outputs contain local identity data. Keep them outside source control.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_out(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields.split(","))
        writer.writerows(rows)


def count_bad(tags):
    return [k for k, v in Counter(tags).items() if v != 1 or not k or k == "0"]


def workbook(path):
    from openpyxl import load_workbook

    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = iter(book["Sheet2"].values)
        first, second = next(rows), next(rows)
        if (
            first[0] != "定日镜序号"
            or tuple(second[1:4]) != ("Y/东坐标", "X/北坐标", "标高")
            or "1954" not in first[1]
            or "1985" not in first[1]
            or "KKS" not in second[10]
        ):
            raise ValueError("工作簿列名或投影基准已变化")
        inventory, exceptions = {}, []
        for line, row in enumerate(rows, 3):
            if not any(v is not None for v in row[:13]):
                continue
            raw = str(row[12] or "").strip()
            kind = "移走" if "被TC移走" in raw else "待定" if "待定" in raw else "待核" if raw else "候选"
            try:
                serial = int(row[0])
                xyz = np.array(row[1:4], float)
                xy = np.array([row[5], row[4]], float)
                if (
                    serial != row[0]
                    or serial <= 0
                    or serial in inventory
                    or not np.isfinite(xyz).all()
                    or not np.isfinite(xy).all()
                    or np.max(abs(xyz[:2] - [415500.0, 4831000.0] - xy)) > 0.001
                ):
                    raise ValueError("坐标、序号或 AB 对照异常")
            except (ValueError, TypeError) as err:
                exceptions.append([line, row[0], str(err)])
                continue
            inventory[serial] = (
                xyz,
                xy,
                kind,
                str(row[10] or ""),
                str(row[11] or ""),
                raw,
                str(row[7]),
                str(row[8]),
                str(row[9]),
            )
        return inventory, exceptions
    finally:
        book.close()


def enu(xyz, angle, origin, offset):
    # Independent matrix convention for row vectors in radians.
    c, s = np.cos(angle), np.sin(angle)
    return (np.asarray(xyz) - origin) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) + [0, 0, offset]


def compare_cad(path, inventory, dest, wasm=None):
    doc = json.loads(path.read_text(encoding="utf8"))
    entities = doc["OBJECTS"]
    all_points = [r for r in entities if r.get("entity") == "POINT"]
    # Title block and legend point are not field entities. Match a text
    # identity in the immediate vicinity, then compare its independent xyz.
    texts = [o for o in entities if o.get("entity") == "TEXT" and "ins_pt" in o]
    tags = [o for o in texts if str(o["text_value"]).strip().isdigit()]
    ref = cKDTree([o["ins_pt"][:2] for o in tags])
    codes = {r[3] for r in inventory.values() if r[2] != "移走"}
    identifiers = [o for o in texts if o["text_value"] in codes]
    # CAD justification changes the text insertion offset according to
    # string length. Join on exact controller code, exact elevation and
    # vicinity (one design pitch), independently of closest serial TEXT.
    native, second = defaultdict(list), defaultdict(list)
    for r in identifiers:
        native[r["text_value"]].append([*r.get("alignment_pt", r["ins_pt"])[:2], r.get("elevation", 0.0)])
    if wasm:
        for r in json.loads(wasm.read_text(encoding="utf8")):
            if r.get("text") in codes:
                a = r["endPoint"]
                second[r["text"]].append([a["x"], a["y"], r["elevation"]])

    def match(mapping, code, a):
        return [
            np.linalg.norm(np.array(v[:2]) - a[:2])
            for v in mapping.get(code, [])
            if abs(v[2] - a[2]) < 1.0e-6 and np.linalg.norm(np.array(v[:2]) - a[:2]) < 9.65
        ]

    native_missing, secondary_missing = set(), set()
    results, other, rows = defaultdict(list), [], []
    for r in all_points:
        a = np.array([r[k] for k in "xyz"])
        distance, i = ref.query(a[:2])
        serial = int(tags[i]["text_value"])
        if distance > 3.0 or serial not in inventory or a[2] == 0:
            other.append([r["index"], *a, "无邻近镜号或非镜位图层"])
            continue
        xyz, xy, kind, controller, *_ = inventory[serial]
        delta = a - np.r_[xy, xyz[2]]
        if np.linalg.norm(delta[:2]) > 100 and any(
            q.get("text_value") == "图例：" for q in entities[r["index"] : r["index"] + 15]
        ):
            other.append([r["index"], *a, "图例"])
            continue
        first = match(native, controller, a)
        other_reader = match(second, controller, a)
        if len(first) != 1:
            native_missing.add(serial)
        if wasm and len(other_reader) != 1:
            secondary_missing.add(serial)
        code_ok = len(first) == 1 or len(other_reader) == 1
        results[serial].append(r["index"])
        rows.append(
            [
                serial,
                r["index"],
                kind,
                *a,
                *delta,
                min(first, default=None),
                min(other_reader, default=None),
                code_ok,
            ]
        )
    csv_out(
        dest / "cad-by-id.csv",
        "id,cad_index,status,B,A,H,d_B,d_A,d_H,native_label_distance_m,second_label_distance_m,controller_matched",
        rows,
    )
    csv_out(dest / "cad-excluded.csv", "cad_index,B,A,H,reason", other)
    expect = {k for k, v in inventory.items() if v[2] != "移走"}
    return dict(
        reader=doc["created_by"],
        raw_points=len(all_points),
        non_mirror_entities=len(other),
        matched=len(expect & results.keys()),
        missing=sorted(expect - results.keys()),
        extra=sorted(results.keys() - expect),
        text_links=len(tags),
        controller_texts=len(identifiers),
        primaryTextMissing=sorted(native_missing),
        secondTextMissing=sorted(secondary_missing),
        secondReader="libredwg-web 0.9.12 / error code 64" if wasm else None,
        repeated={k: v for k, v in results.items() if len(v) > 1},
        unmatchedController=[r[0] for r in rows if not r[-1]],
        tolerance_m=1.0e-6,
        coordinateMismatch=sorted({r[0] for r in rows if max(map(abs, r[6:9])) > 1.0e-6}),
        maxComponentM=max(max(map(abs, r[6:9])) for r in rows),
    )


def audit(args):
    dest = args.out
    dest.mkdir(parents=True, exist_ok=False)
    table, exceptions = workbook(args.xlsx)
    count = Counter(r[2] for r in table.values())
    csv_out(dest / "invalid.csv", "sheet_row,id,issue", exceptions)
    csv_out(
        dest / "inventory.csv",
        "id,easting,northing,plate,B,A,status,controller_kks,column_kks,remark,ring,column,zone",
        ([k, *r[0], *r[1], *r[2:]] for k, r in table.items()),
    )
    use = {k: v for k, v in table.items() if v[2] == "候选"}
    coords = np.stack([r[0] for r in use.values()])
    ids = np.array(list(use))
    all_keys = [key for r in table.values() if r[2] != "移走" for key in r[3:5]]
    bad = count_bad(all_keys)
    repeats = count_bad([tuple(r[0][:2]) for r in table.values()])
    origin = np.array([args.east, args.north, args.base])
    angle = np.arctan(np.sin(np.deg2rad(43.6183686667)) * np.tan(np.deg2rad(94.9670648611 - 96)))
    angle = angle if args.rotation is None else np.radians(args.rotation)
    pivots = enu(coords, angle, origin, args.offset)
    back = enu(pivots, -angle, [0.0, 0.0, args.offset], 0.0) + origin
    csv_out(dest / "expected.csv", "id,x,y,z", ([k, *v] for k, v in zip(ids, pivots)))
    tree = cKDTree(pivots[:, :2])
    distances, neighbors = tree.query(pivots[:, :2], k=2)
    radius = np.linalg.norm(pivots[:, :2], axis=1)
    pairs = sorted(tree.query_pairs(9.65))
    close = [[int(ids[i]), int(ids[j]), float(np.linalg.norm(pivots[i, :2] - pivots[j, :2]))] for i, j in pairs]
    csv_out(dest / "spacing.csv", "id1,id2,horizontal_m", close)
    theta = np.degrees(np.arctan2(pivots[:, 0], pivots[:, 1]))
    sector = lambda a: np.floor((theta + a) % 360 / 22.5).astype(int)
    sensitivity = {}
    for x in (-0.7, 0.0, 0.7, -float(np.degrees(angle))):
        v = sector(x)
        sensitivity[str(x)] = dict(
            changed=int((v != sector(0)).sum()), counts=np.bincount(v, minlength=16).tolist()
        )
    csv_out(
        dest / "azimuth.csv",
        "id,angle_true,nominal,minus_0.7,plus_0.7,grid_north",
        zip(ids, theta % 360, sector(0), sector(-0.7), sector(0.7), sector(-np.degrees(angle))),
    )
    ring = np.array([r[6].lstrip("0") == "" for r in use.values()])
    near = coords[ring, :2] - origin[:2]
    centre = np.linalg.lstsq(np.c_[2 * near, np.ones(len(near))], (near**2).sum(axis=1), rcond=None)[0][:2]
    radii = np.linalg.norm(near - centre, axis=1)
    checks = {}
    if args.crosswalk:
        with args.crosswalk.open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        existing = {int(r["id"]): r for r in rows}
        checks = dict(
            missing=sorted(use.keys() - existing.keys()),
            extra=sorted(existing.keys() - use.keys()),
            duplicate=len(rows) - len(existing),
            mismatch=[
                k
                for k in existing.keys() & use.keys()
                if (existing[k]["controller_kks"], existing[k]["column_kks"]) != use[k][3:5]
            ],
        )
    result = dict(
        schema="hami-source-audit/1",
        status="候选布置，待竣工核对",
        surveyApproved=False,
        workbook=sha(args.xlsx),
        drawing=sha(args.dwg) if args.dwg else None,
        invalid=exceptions,
        raw=len(table),
        statusCounts=count,
        unknownStatus=count["待核"],
        design=14366,
        candidate=len(use),
        delta=len(use) - 14366,
        fieldAvailability="缺当日可用清单",
        missingOrRepeatedKKS=bad,
        repeatedLocations=repeats,
        identity=checks,
        weatherStations="未取得有位置和站号的气象站表，未补点",
        datum="北京 1954 / 1985 国家高程基准",
        base=origin.tolist(),
        offset=args.offset,
        northDegrees=float(np.degrees(angle)),
        approximation="三度投影带 CM 96E 子午线收敛近似，未计比例改正",
        sensitivity=sensitivity,
        roundTripMaxM=float(abs(back - coords).max()),
        ring0=dict(
            n=int(ring.sum()),
            origin=(centre + origin[:2]).tolist(),
            radius=float(radii.mean()),
            sigma=float(radii.std()),
            median=float(np.median(coords[ring, 2])),
        ),
        allPlates=[float(min(t[0][2] for t in table.values())), float(max(t[0][2] for t in table.values()))],
        plateRange=[float(coords[:, 2].min()), float(coords[:, 2].max())],
        nearestTowerM=float(radius.min()),
        inside125=ids[radius < 125].tolist(),
        minSpacingM=float(distances[:, 1].min()),
        below965=len(close),
        quadrants=[
            int(np.sum((pivots[:, 0] * ex > 0) & (pivots[:, 1] * ny > 0)))
            for ex, ny in [(1, 1), (1, -1), (-1, -1), (-1, 1)]
        ],
    )
    result["expectedSha256"] = sha(dest / "expected.csv")
    result["crosswalkSha256"] = sha(args.crosswalk) if args.crosswalk else None
    if args.cad_json:
        result["cad"] = compare_cad(args.cad_json, table, dest, args.wasm_json)
    (dest / "source-audit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    if (
        exceptions
        or count["待核"]
        or bad
        or repeats
        or any(checks.values())
        or any(
            result.get("cad", {}).get(k)
            for k in ("missing", "extra", "coordinateMismatch", "unmatchedController")
        )
    ):
        raise SystemExit("身份或坐标异常，详见本地差异表")
    print("候选镜位", len(use), "设计差值", len(use) - 14366, "最近间距", distances[:, 1].min())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xlsx", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dwg", type=Path)
    parser.add_argument("--cad-json", type=Path, help="同一 DWG 经 dwgread -O JSON 离线提取")
    parser.add_argument("--wasm-json", type=Path, help="可选，LibreDWG Web 导出实体")
    parser.add_argument("--crosswalk", type=Path)
    parser.add_argument("--east", type=float, default=416501.5)
    parser.add_argument("--north", type=float, default=4831770.0)
    parser.add_argument("--base", type=float, default=713.9787)
    parser.add_argument("--offset", type=float, default=4.62)
    parser.add_argument("--rotation", type=float)
    audit(parser.parse_args())
