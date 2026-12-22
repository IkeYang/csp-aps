"""Hami import works without distributing the project workbook in the repository."""

import csv
import importlib.util
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pytest

from cspaps import load_case
from cspaps.field import build_field

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("adapt_hami", ROOT / "scripts/adapt_hami.py")
hami = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hami)


def source_workbook(path, *, duplicate=False):
    """Construct the shared string and worksheet parts with synthetic test serials."""
    ns = hami.NS
    strings = ET.Element(ns + "sst")
    sheet = ET.Element(ns + "worksheet")
    data = ET.SubElement(sheet, ns + "sheetData")
    rows = [
        {"A": "定日镜序号"},
        dict(B="Y/东坐标", C="X/北坐标", D="标高", H="环号", I="列号", J="区号",
             K="定日镜控制箱KKS编码", L="定日镜立柱KKS编码", M="备注"),
        dict(A=11, B=416701.5, C=4831770, D=714, E=770, F=1201.5,
             H="00", I="004", J="A", K="controller1", L="pole1"),
        dict(A=12, B=416501.5, C=4831570, D=713, E=570, F=1001.5,
             K=0, L=0, M="99-001被TC移走"),
        dict(A=16, B=416501.5, C=4831970, D=715, E=970, F=1001.5,
             H="02", I="005", J="B", K="controller1" if duplicate else "controller2",
             L="pole2", M="该定日镜待定，气象站位置"),
    ]
    for n, row in enumerate(rows, 1):
        element = ET.SubElement(data, ns + "row", r=str(n))
        for col, value in row.items():
            cell = ET.SubElement(element, ns + "c", r=f"{col}{n}")
            if isinstance(value, str):
                cell.set("t", "s")
                index = len(strings)
                ET.SubElement(ET.SubElement(strings, ns + "si"), ns + "t").text = value
                value = index
            ET.SubElement(cell, ns + "v").text = str(value)
    with ZipFile(path, "w") as z:
        z.writestr("xl/sharedStrings.xml", ET.tostring(strings))
        z.writestr("xl/worksheets/sheet1.xml", ET.tostring(sheet))
    return path


def load_import(tmp_path):
    case = load_case(hami.OUTPUT / "case.yaml")
    case.field.layout_file = str(tmp_path / "layout.csv")
    return case, build_field(case)


def test_hami_layout_and_crosswalk(tmp_path):
    book = source_workbook(tmp_path / "example.xlsx")
    assert hami.adapt(book, tmp_path) == 1
    case, field = load_import(tmp_path)
    assert case.heliostat.area == pytest.approx(48.5)
    assert case.receiver.n_panels == 16
    assert field.ids.tolist() == [11]
    assert -0.714 < hami.GRID_NORTH_DEG < -0.712
    assert field.xyz[0, 1] == pytest.approx(2.4874, abs=0.001)
    assert field.xyz[0, 2] == pytest.approx(714 + 4.62 - 713.9787)
    assert hami.adapt(book, tmp_path, include_pending=True, grid_north_deg=90,
                      tower_elevation_m=710, pivot_offset_m=1) == 2
    _, field = load_import(tmp_path)
    assert field.ids.tolist() == [11, 16]
    assert field.xyz.tolist() == [[0, -200, 5], [200, 0, 6]]
    with (tmp_path / "kks_map.csv").open(encoding="utf-8") as stream:
        first, second = csv.DictReader(stream)
    assert (first["id"], first["ring"], first["column"]) == ("11", "00", "004")
    assert (second["id"], second["controller_kks"], second["column_kks"]) == ("16", "controller2", "pole2")
    assert "待定" in second["remark"]


def test_hami_rejects_duplicate_pending_kks(tmp_path):
    book = source_workbook(tmp_path / "duplicate.xlsx", duplicate=True)
    with pytest.raises(ValueError, match="duplicate KKS"):
        hami.adapt(book, tmp_path)
    assert not (tmp_path / "layout.csv").exists()


@pytest.mark.skipif(not hami.SOURCE.is_file(), reason="site workbook is kept outside the repository")
@pytest.mark.parametrize("include_pending, expected", [(False, 14500), (True, 14560)])
def test_hami_local_workbook(tmp_path, include_pending, expected):
    assert hami.adapt(hami.SOURCE, tmp_path, include_pending=include_pending) == expected
    _, field = load_import(tmp_path)
    assert field.xyz.shape == (expected, 3)
    assert not field.dropped
    assert not set(field.ids) & {3036, 3115, 10588, 10648}
    assert (3057 in field.ids) == include_pending
    with (tmp_path / "kks_map.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [int(r["id"]) for r in rows] == field.ids.tolist()
    assert sum("待定" in r["remark"] for r in rows) == (60 if include_pending else 0)
