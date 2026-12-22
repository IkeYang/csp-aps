"""First-time engineer acceptance paths for static APS and cloud replay."""

from pathlib import Path

import pandas as pd
import pytest

from tests.conftest import ROOT, small_case_dict

pytest.importorskip("streamlit")


def _app(monkeypatch, tmp_path, case_dict=None, timeout=900):
    from streamlit.testing.v1 import AppTest

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CSPAPS_GUI_SYNC", "1")
    at = AppTest.from_file(str(Path(ROOT) / "src" / "cspaps" / "gui_app.py"), default_timeout=timeout)
    if case_dict is not None:
        at.session_state["case_dict"] = case_dict
        at.session_state["base_dir"] = str(ROOT)
        at.session_state["ver"] = 1
    return at


def _text(at) -> str:
    return " ".join(m.value for m in at.markdown)


def test_task1_home_example_single_instant_hotspot_and_margin(monkeypatch, tmp_path):
    """Pick the right task on the home page, run the example, read the hotspot and the remaining margin."""
    at = _app(monkeypatch, tmp_path)
    at.run()
    assert not at.exception
    assert at.button(key="home_aps_demo") and at.button(key="home_cloud")
    at.button(key="home_aps_demo").click().run()
    assert at.session_state["page"] == "瞄准优化" and at.session_state["demo_data"]
    sections = [item.value for item in at.markdown]
    preview_index = next(i for i, text in enumerate(sections) if "场地预览" in text)
    inputs_index = next(i for i, text in enumerate(sections) if "运行工况" in text)
    assert preview_index < inputs_index
    assert at.get("plotly_chart")[0].key == "site_aps"
    at.button(key="btn_single").click().run()
    assert not at.exception and not at.error
    s = at.session_state["res_single"]["summary"]
    mc, chk = s["margin_check"], s["flux_check"]
    text = _text(at)
    panel = mc.get("hotspot_panel", chk["hotspot"]["panel"])
    assert f"最热点在第 {panel} 号管屏" in text
    allowed_kw = mc["allowed_fraction"] * chk["peak_flux_kw_m2"] / mc["peak_fraction"]
    left = allowed_kw - chk["peak_flux_kw_m2"]
    assert f"还有 {left:.0f} kW/m²" in text and left >= 0  # the margin left is shown and the plan keeps it
    assert mc["within_margin"]


def test_task2_dni_table_with_a_bad_row_is_found_and_fixed(monkeypatch, tmp_path):
    """Import an own DNI table, find the faulty row from the preview, fix it and continue."""
    at = _app(monkeypatch, tmp_path, small_case_dict())
    at.run()
    at.button(key="home_aps_own").click().run()
    assert at.session_state["page"] == "瞄准优化" and at.session_state["own_data"] == "aps"
    at.radio(key="aps_dni_src").set_value("upload").run()
    bad = "x,y,dni\n-120,-120,850\n120,-120,870\n-120,120,\n120,120,900\n0,0,880\n"
    at.file_uploader(key="s_now").set_value(("my_dni.csv", bad.encode(), "text/csv")).run()
    errors = [e.value for e in at.error]
    assert any("第 3 行" in e and "dni" in e for e in errors)  # the faulty row is named
    assert at.button(key="btn_single").disabled  # nothing is solved with a stale / broken table
    good = bad.replace("-120,120,\n", "-120,120,860\n")
    at.file_uploader(key="s_now").set_value(("my_dni.csv", good.encode(), "text/csv")).run()
    assert not any("第 3 行" in e.value for e in at.error)
    assert not at.button(key="btn_single").disabled
    at.button(key="btn_single").click().run()
    assert not at.exception
    aims = pd.read_csv(at.session_state["res_single"]["files"]["aims_csv"])
    assert aims["dni_w_m2"].between(850, 900).all() and aims["dni_w_m2"].std() > 0  # every mirror its own DNI


def test_retired_page_recovers_to_aps_and_keeps_case(monkeypatch, tmp_path):
    at = _app(monkeypatch, tmp_path, small_case_dict())
    at.session_state["page"] = "布局优化"
    at.run()
    assert not at.exception and at.session_state["page"] == "总览"
    assert not any("布局" in button.label for button in at.button)
    at.button(key="home_cloud").click().run()
    assert not at.exception and at.session_state["page"] == "云影回放"
    assert at.session_state["case_dict"]["name"] == "tiny"
    assert at.button(key="btn_rt")


def test_history_excludes_retired_jobs_without_deleting_them(monkeypatch, tmp_path):
    import json

    folder = tmp_path / "results" / "gui" / "tiny"
    for task in ("layout_value", "annual", "aps"):
        path = folder / task / "run.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"task": task, "status": "done", "finished": "2026-12-18"}))
    at = _app(monkeypatch, tmp_path, small_case_dict())
    at.run()
    at.radio(key="page").set_value("运行记录").run()
    assert not at.exception
    assert at.multiselect(key="history_task_filter").value == ["aps"]
    assert len(at.selectbox(key="history_run_pick").options) == 1
    assert (folder / "annual" / "run.json").is_file()
