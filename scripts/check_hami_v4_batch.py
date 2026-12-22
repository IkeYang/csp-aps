"""Cross-check CLI and browser AFD sweeps against independent, physical-height formulas."""

from __future__ import annotations

import argparse

import numpy as np
from check_hami_v4_evidence import need
from check_hami_v4_reproduction import verify as compare_scenes

from cspaps.hami_v3.common import NOTE, csv_out, heat, incident, key, means, sha
from cspaps.hami_v4.archive import folder_for
from cspaps.hami_v4.batch import load_batch
from cspaps.hami_v4.exchange import load_scene
from cspaps.hami_v4.plans import beams, static_snapshot
from cspaps.hami_v4.refine import reviewed
from cspaps.hami_v4.resources import ensure_capacity, limit
from cspaps.hami_v4.spec import OUT, ROOT, digest, normalize, read, write

DEST = OUT / "validation/afd-batch"


def check_one(row, frozen):
    root = folder_for(row["run_id"])
    scene = load_scene(root, root.name, row["scene_sha"])
    data = scene.data
    cfg, sc = normalize(data["cfg"])
    panel_xy = static_snapshot(cfg)
    need(
        cfg["modifier"] == "off_fixed" and cfg["scope"] == "all_panels" and cfg["beta"] == 0.10,
        "作用屏和温流修正",
    )
    code = row["scenario"]
    need(
        sc.id == row["scenario_id"] and sc.code == code and digest(cfg) == row["config_digest"], "标准化场景"
    )
    need(list(panel_xy.kks) == data["kks"] and len(data["kks"]) == 14500, "逐镜序号")
    mask, pose, _ = scene.controls[0]
    need(key(pose, mask) == row["plan_id"], "原始计划标识")
    if row["method"] == "fixed_old":
        ref_data = load_scene(folder_for(frozen["id"]), frozen["id"], frozen["sha"])
        a, b, _ = ref_data.controls[0]
        need(
            np.array_equal(mask, a) and np.array_equal(pose, b) and data["static"]["fixed_from"] == frozen,
            "固定镜单改变",
        )
    summary = reviewed(read(root / "manifest.json"))
    need(summary["seal"] == row["refinement_seal"] and len(summary["records"]) == 75, "加密复核")
    need(np.array_equal(mask, mask & panel_xy.available), "可用镜")
    beam = beams(panel_xy, pose)
    out = []
    for i, g in enumerate(panel_xy.grids):
        ref = data["static"]["checks"][i]
        l0 = {"S1": 700, "S2": 850, "S3": 1000, "S4": 1150, "S5": 1300}[code[:2]]
        nz, na = g.shape
        u = np.repeat((np.arange(nz, dtype=float) + 0.5) / nz, na)
        need(code[3:] in ("P0", "P3"), "验收只含 P0 和 P3")
        expected = l0 * (
            1.0 + (0.05 * (1.0 - 3.0 * (2.0 * u - 1.0) ** 2) if code[3:] == "P3" else np.zeros_like(u))
        )
        l = sc.grid(g, panel_xy.model.rec, means(data["static"]["steady"]), cfg["flow"])
        need(key(l) == ref["limits_id"] == row["levels"][i], "实际限值摘要不一致")
        err = float(np.abs(l - expected).max())
        need(err < 1e-8, "高度解析式")
        given = incident(beam, g, mask)
        if i == 0:
            need(np.array_equal(l, scene.shape.ravel()), "回放格与基础曲线不符")
            need(np.max(np.abs(given - scene.controls[0][2][0].ravel())) < 1e-8, "原始热图")
        m = expected * 0.95 - given
        delta = float(m.min() - ref["left"])
        need(abs(delta) < 1e-8 and np.all(given <= 0.95 * expected) == ref["check_pass"], "整镜判定")
        need(abs((0.938 * expected - given).min() - ref["work_left"]) < 1e-8, "连续工作线")
        need(abs(heat(given, g).sum() - ref["power_mw"]) < 1.0e-7, "重算吸收功率")
        out.append(
            dict(
                id=root.name,
                scenario=code,
                scenario_id=sc.id,
                method=row["method"],
                plan_id=row["plan_id"],
                grid=ref["grid"],
                cells=len(given),
                limits_id=ref["limits_id"],
                max_error_kw=err,
                margin_error_kw=delta,
                work_left=ref["work_left"],
                check_left=ref["left"],
                static_passed=ref["check_pass"],
                notice=NOTE,
            )
        )
    return out


def main():
    limit()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli-only", action="store_true")
    parser.add_argument("--index", default=ROOT / "cases/hami_v4/release.json")
    args = parser.parse_args()
    idx = read(args.index)["batches"]
    final = {k: load_batch(idx[k]) for k in ("sweep", "fixed", "invalid")}
    need(all(d["complete"] for d in final.values()), "缺少完整批次")
    bad = final["invalid"]["rows"]
    need(
        [v["status"] for v in bad] == ["reviewed", "unassessed", "reviewed"]
        and "passed" not in bad[1]
        and "event_aps_mwh" not in bad[1],
        "失败项未隔离",
    )
    need(
        all(
            d["method"] == m for d, m in [(final["sweep"], "recompute_static"), (final["fixed"], "fixed_old")]
        ),
        "批次口径",
    )
    for a, b in zip(final["sweep"]["rows"], final["fixed"]["rows"], strict=True):
        need(
            a["config_digest"] == b["config_digest"]
            and a["levels"] == b["levels"]
            and a["input_id"] == b["input_id"],
            "配对工况",
        )
    browser = {}
    if not args.cli_only:
        check = read(DEST / "browser.json")
        need(not check["errors"] and check["checks"][-1]["test"] == "批量验收通过", "浏览器验收")
        browser = {k: load_batch(check["checks"][-1][k]) for k in ("sweep", "fixed")}
    records = []
    matches = []
    for mode in ("fixed", "sweep"):
        cli = final[mode]
        need(len(cli["rows"]) == 6, "缺六条预设")
        for r in cli["rows"]:
            ensure_capacity(DEST, 0.5)
            records.extend(check_one(r, cli["request"].get("reference")))
            print(r["run_id"], r["scenario"], r["passed"], flush=True)
        if browser:
            for web in browser[mode]["rows"]:
                match = next(v for v in cli["rows"] if v["scenario"] == web["scenario"])
                pair = compare_scenes([folder_for(match["run_id"]), folder_for(web["run_id"])])
                mr = read(OUT / "refinements" / match["run_id"] / "result.json")
                br = read(OUT / "refinements" / web["run_id"] / "result.json")
                need(mr["records"] == br["records"] and mr["stats"] == br["stats"], "加密判定详情")
                matches.append(
                    dict(
                        method=mode,
                        code=web["scenario"],
                        cli=match["run_id"],
                        web=web["run_id"],
                        digest=pair["canonical_sha256"],
                        static_hashes=match["levels"],
                        retested=len(mr["records"]),
                    )
                )
    need(len(records) == 36 and (args.cli_only or len(matches) == 9), "核对数量")
    target = DEST / "grids.csv"
    csv_out(target, records)
    result = dict(
        ids=idx,
        web={k: d["id"] for k, d in browser.items()},
        cells=sum(r["cells"] for r in records),
        max_limit_error=max(r["max_error_kw"] for r in records),
        max_margin_error=max(abs(r["margin_error_kw"]) for r in records),
        grid_records=len(records),
        grid_sha=sha(target),
        matches=matches,
        notice=NOTE,
    )
    for k, d in final.items():
        csv_out(DEST / (k + ".csv"), d["rows"])
        write(DEST / (k + ".json"), d)
    write(DEST / ("cli-grids.json" if args.cli_only else "checked.json"), result)
    print(result["cells"], result["max_limit_error"], len(matches))


if __name__ == "__main__":
    main()
