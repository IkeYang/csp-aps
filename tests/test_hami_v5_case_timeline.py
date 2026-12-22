"""Case playback chart data follows the sealed branch clock."""
import pytest

from cspaps.hami_v5.catalog import frame, scene, timeline


@pytest.mark.hami_archive
def test_case_timeline_returns_sealed_thermal_and_optical_series():
    result = timeline("B", "aps")
    assert result["case"] == "B" and result["branch"] == "aps"
    assert result["rows"][0]["t"] == result["start"]
    assert result["rows"][-1]["t"] == result["end"]
    row = next(item for item in result["rows"] if item["t"] == 112.)
    assert row["valid"] is True
    assert row["margin"] > 0
    assert row["power"] > 0 and row["online"] > 0
    assert 500 < row["tempA"] < 600 and 500 < row["tempB"] < 600
    assert row["flowA"] > 0 and row["flowB"] > 0


def test_case_timeline_can_track_a_fixed_receiver_cell_across_branches():
    archive = scene("B")
    position = frame("B", "hold", 112.)["point"]["position"]
    nz, na = archive.data["grid"]
    receiver = archive.data["receiver"]
    cell = min(nz - 1, int((position["z_m"] - receiver["bottom"]) / receiver["height"] * nz)) * na
    cell += int(position["az_deg"] / 360 * na)
    result = timeline("B", "aps", cell=cell)
    hold = timeline("B", "hold", cell=cell)
    a = next(item for item in result["rows"] if item["t"] == 112.)
    b = next(item for item in hold["rows"] if item["t"] == 112.)
    assert a["spotFD"] < a["spotLimit"]
    assert b["spotFD"] > b["spotLimit"]
