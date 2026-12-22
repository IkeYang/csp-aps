#!/usr/bin/env python3
"""Convert the Hami phase 1 workbook to a local APS layout and KKS crosswalk.

The drawing 2TD-K-30 supplies the inferred tower origin and identifies Z as
column end plate elevation. The unknown tower grade is proxied by the median
of ring 00. Treating the plate as local grade is a separate approximation.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT.parent / "APS2026.12.10进展" / "哈密50MW提资数据" / "哈密50MW提资数据"
          / "定日镜坐标及KKS编码.xlsx")
OUTPUT = ROOT / "cases" / "hami_phase1"
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
# Centre fitted from the 79 ring-00 mirror coordinates in the current XLSX.
# It matches the DWG/XLSX mirror coordinates, but still needs survey-control confirmation.
TOWER_E, TOWER_N = 416501.5, 4831770.0
TOWER_ELEVATION_M = 713.9787
PIVOT_OFFSET_M = 4.62
# Approximate meridian convergence of Beijing 1954 / 3-degree GK, CM 96 E.
# This is the clockwise azimuth of grid north from true north at the site.
GRID_NORTH_DEG = math.degrees(math.atan(math.tan(math.radians(94.9670648611 - 96))
                                        * math.sin(math.radians(43.6183686667))))


def read_rows(path: Path):
    """Read cached values from Sheet2 (the first worksheet in the source)."""
    with ZipFile(path) as book:
        strings = ["".join(t.text or "" for t in item.iter(NS + "t"))
                   for item in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        with book.open("xl/worksheets/sheet1.xml") as sheet:
            for _, row in ET.iterparse(sheet):
                if row.tag != NS + "row":
                    continue
                number = int(row.attrib["r"])
                values = {}
                for cell in row.iter(NS + "c"):
                    col = cell.attrib["r"].rstrip("0123456789")
                    value = cell.findtext(NS + "v")
                    if cell.get("t") == "inlineStr":
                        value = "".join(t.text or "" for t in cell.iter(NS + "t"))
                    if col in "ABCDEFGHIJKLM" and cell.get("t") == "e":
                        raise ValueError(f"spreadsheet error at {col}{number}: {value}")
                    if value is not None:
                        if cell.get("t") == "s":
                            value = strings[int(value)]
                        values[col] = value.strip()
                row.clear()
                if number == 1 and values.get("A") != "定日镜序号":
                    raise ValueError("expected Hami mirror serials in column A")
                if number == 2:
                    if [values.get(c) for c in "BCD"] != ["Y/东坐标", "X/北坐标", "标高"]:
                        raise ValueError("expected projected east, north and elevation in B:D")
                    if [values.get(c) for c in "HIJM"] != ["环号", "列号", "区号", "备注"] or not (
                        values.get("K") == "定日镜控制箱KKS编码" and values.get("L", "").startswith("定日镜立柱KKS编码")
                    ):
                        raise ValueError("expected ring, column, zone, two KKS codes and remark in H:M")
                if number >= 3 and any(c in values for c in "ABCDEFGHIJKLM"):
                    if any(not values.get(c) for c in "ABCD"):
                        raise ValueError(f"missing serial or coordinates at row {number}")
                    yield values


def adapt(path: Path, output_dir: Path, *, include_pending: bool = False,
          tower_elevation_m: float = TOWER_ELEVATION_M, pivot_offset_m: float = PIVOT_OFFSET_M,
          grid_north_deg: float = GRID_NORTH_DEG) -> int:
    """Rotate local grid offsets to approximate ENU, neglecting projection scale."""
    if not all(math.isfinite(v) for v in (tower_elevation_m, pivot_offset_m, grid_north_deg)):
        raise ValueError("non-finite tower elevation, pivot offset or grid north angle")
    angle = math.radians(grid_north_deg)
    cos, sin = math.cos(angle), math.sin(angle)
    layout, mapping = [], []
    ids, positions, codes = set(), set(), set()
    for row in read_rows(path):
        serial = int(row["A"])
        east, north, plate = (float(row[c]) for c in "BCD")
        if serial <= 0 or serial in ids or (east, north) in positions:
            raise ValueError(f"invalid or duplicate serial/position at mirror {serial}")
        ids.add(serial)
        positions.add((east, north))
        if not all(math.isfinite(v) for v in (east, north, plate)):
            raise ValueError(f"non-finite coordinates at mirror {serial}")
        if not (math.isclose(east - 415500, float(row["F"]), abs_tol=0.001)
                and math.isclose(north - 4831000, float(row["E"]), abs_tol=0.001)):
            raise ValueError(f"projected and AB coordinates disagree at mirror {serial}")
        note = row.get("M", "")
        if "被TC移走" in note:
            continue
        pending = "待定" in note
        if note and not pending:
            raise ValueError(f"unrecognised status at mirror {serial}: {note}")
        for col in "KL":
            code = row.get(col)
            if not code or code == "0" or code in codes:
                raise ValueError(f"missing or duplicate KKS at mirror {serial}")
            codes.add(code)
        if pending and not include_pending:
            continue
        de, dn = east - TOWER_E, north - TOWER_N
        x, y = de * cos + dn * sin, dn * cos - de * sin
        z = plate + pivot_offset_m - tower_elevation_m
        layout.append((serial, f"{x:.6f}", f"{y:.6f}", f"{z:.6f}"))
        mapping.append((serial, row["K"], row["L"], row["J"], row["H"], row["I"], note))
    if not layout:
        raise ValueError("no usable Hami mirrors")
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, columns, data in (
        ("layout.csv", "id,x,y,z", layout),
        ("kks_map.csv", "id,controller_kks,column_kks,zone,ring,column,remark", mapping),
    ):
        with (output_dir / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns.split(","))
            writer.writerows(data)
    return len(layout)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xlsx", type=Path, default=SOURCE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--include-pending", action="store_true")
    parser.add_argument("--tower-elevation-m", type=float, default=TOWER_ELEVATION_M)
    parser.add_argument("--pivot-offset-m", type=float, default=PIVOT_OFFSET_M,
                        help="height from column end plate to rotation centre")
    parser.add_argument("--grid-north-deg", type=float, default=GRID_NORTH_DEG,
                        help="grid north clockwise from true north, 0 keeps projected axes")
    args = parser.parse_args()
    count = adapt(args.xlsx, args.output_dir, include_pending=args.include_pending,
                  tower_elevation_m=args.tower_elevation_m, pivot_offset_m=args.pivot_offset_m,
                  grid_north_deg=args.grid_north_deg)
    print(f"{count} mirrors in {args.output_dir} (grid north {args.grid_north_deg:.6f} deg)")


if __name__ == "__main__":
    main()
