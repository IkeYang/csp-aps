"""Controlled A–F trials. CSV and run IDs are written as each trial completes."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ..hami_v3.common import csv_out, heat, incident, masked, means
from .archive import folder_for, new_id, run
from .exchange import Scene, load_scene
from .plans import beams, solve_plan
from .resources import ensure_capacity
from .spec import NOTE, OUT, case, normalize, read, write


def experiments():
    for modifier in ["flow", "off_fixed"]:
        for early in [0, 12]:
            for label in "ABCD":
                name = label + ("-fixed" if modifier == "off_fixed" else "") + ("-early" if early else "")
                yield name, dict(**case(label), early=early, modifier=modifier)
    for label in ("E-time", "E-space", "F-age", "F-domain", "F-timeout", "clear", "short"):
        yield label, case(label)
    yield "B-half", dict(**case("B"), dt=0.5)
    yield "B-quarter", dict(**case("B"), dt=0.25)
    yield "G", case("G")
    yield "B-warn", dict(**case("B"), early=12, lookahead=12)
    yield "strict", dict(**case("B"), scenario="S1-P3")
    yield "back", case("B")
    yield "local", dict(weather="local", pump="normal")
    yield "broken", dict(weather="broken", pump="fast")
    yield (
        "custom",
        dict(
            weather="custom",
            cloud=dict(x=-630.0, y=820.0, speed=10.0, radius=390.0, depth=0.86, heading=80.0),
            pump="custom",
            targets=[[0, 426.8, 426.8], [60, 388, 420], [120, 426.8, 426.8]],
        ),
    )
    yield "wide", dict(weather="wide", pump="constant")
    yield "combined", dict(modifier="combined", scenario="S2-P1")
    yield "temperature", dict(modifier="temperature", scenario="S4-P4")
    yield "single", dict(mode="single", scenario="S5-P2")
    yield "manual", dict(initial="manual", initial_outlets=[[305 + 35 * i for i in range(8)]] * 2)
    yield "restricted", dict(unavailable=["10WAB00LC042"], pump="constant")
    yield "partial", dict(delay=145, weather="wide", tail=270)
    yield "custom-AFD", dict(source="custom", mean_kw=965.0, scenario="S3-P3")
    yield (
        "table-AFD",
        dict(source="csv", csv="panel,u,value,type,unit\nE1,0,950,absolute,kW/m2\nE1,1,1040,absolute,kW/m2"),
    )


def direct(root, times, branch="aps"):
    """Independently recompute from masks, poses and DNI, bypassing all compact field tables."""
    data = load_scene(root, root.name)
    cfg, sc = normalize(data.data["cfg"])
    p = solve_plan(cfg, sc)
    s = p.s
    from .field import audit_points, candidates
    points = audit_points(p, candidates(p, cfg)[0])
    result = []
    for t in times:
        f = data.frame(branch, t)
        r = f["record"]
        b = masked(beams(s, f["pose"],on=f["mask"]), f["tau"])
        q = [incident(b, g, f["mask"]) for g in s.grids]
        limit = [sc.grid(g, s.model.rec, means(r["temp"]), r["flow"]) for g in s.grids]

        q.append(incident(b, points, f["mask"]))
        limit.append(sc.shape(points.panel, points.u)*sc.correction(means(r["temp"]), r["flow"])[points.panel])

        def least(scale):
            return min((scale * L - Q).min() for Q, L in zip(q, limit))

        ctrl = data.data["controls"][str(r["action"])]
        err = dict(
            d_fd=np.abs(q[0].reshape(f["fd"].shape) - f["fd"]).max(),
            d_limit=np.abs(limit[0].reshape(f["L"].shape) - f["L"]).max(),
            d_peak=abs(max(v.max() for v in q) - r["fd"]),
            d_power=abs(heat(q[0], s.grids[0]).sum() - r["mw"]),
            d_left=abs(least(sc.check) - r["left"]),
            d_work=abs(least(sc.work) - r["work_left"]),
            d_raw=abs(least(1) - r["raw"]),
            d_ratio=abs(max((Q[L>0] / L[L>0]).max() for Q, L in zip(q, limit) if (L>0).any()) - r["ratio"]),
        )
        if max(err.values()) > 1.0e-7 or not np.isfinite(list(err.values())).all():
            raise ArithmeticError(str(err))
        result.append(dict(run_id=root.name, branch=branch, t=t, action=ctrl["label"], **err))
    return result


def perform(folder=None):
    dest = Path(folder) if folder else OUT / "audits" / new_id("AUDIT")
    dest.mkdir(exist_ok=True, parents=True)
    ensure_capacity(dest, 8)
    info = read(dest / "index.json") if (dest / "index.json").exists() else {}
    rows = []
    for name, cfg in experiments():
        t = time.perf_counter()
        if name in info and (folder_for(info[name]) / "manifest.json").exists():
            meta = read(folder_for(info[name]) / "manifest.json")
        else:
            identifier = new_id()
            print(name, identifier, flush=True)
            try:
                meta = run(cfg, lambda m: None, identifier=identifier, name=name)
            except Exception as exc:
                info[name] = identifier
                print("拒绝", name, str(exc), flush=True)
                write(dest / "index.json", info)
                if name in ("F-age", "F-domain", "F-timeout"):
                    rows.append(dict(case=name, run=identifier, reason=str(exc), valid=False))
                    continue
                import traceback

                traceback.print_exc()
                continue
        info[name] = meta["id"]
        write(dest / "index.json", info)
        for k, r in meta["summary"].items():
            rows.append(
                dict(
                    case=name,
                    run=meta["id"],
                    scenario_id=meta["scenario_id"],
                    strategy=k,
                    delay=meta["cfg"]["delay"],
                    weather=meta["cfg"]["weather"],
                    pump=meta["cfg"]["pump"],
                    boost=meta["cfg"]["boost"],
                    early=meta["cfg"]["early"],
                    modifier=meta["cfg"]["modifier"],
                    dt=meta["cfg"]["dt"],
                    reason="|".join(r["reasons"]),
                    notice=NOTE,
                    **r,
                )
            )
        csv_out(dest / "comparison.csv", rows)
        a = meta["summary"]["aps"]
        print(
            name,
            round(time.perf_counter() - t, 1),
            "s",
            a["passed"],
            a["reasons"],
            a["changed"],
            a["min_left"],
            a["energy"],
            flush=True,
        )
    return dest


def audit(folder):
    folder = Path(folder)
    idx = read(folder / "index.json")
    missing = {k for k, _ in experiments()} - set(idx)
    if missing:
        raise ValueError(f"尚未完成的测试有 {missing}")

    def model(k):
        return load_scene(folder_for(idx[k]), idx[k])

    def stats(k, mode="aps"):
        return read(folder_for(idx[k]) / "manifest.json")["summary"][mode]

    tests = {}

    def test(label, value):
        tests[label] = bool(value)
        print("通过" if value else "失败", label, flush=True)

    for name in ("F-age", "F-timeout", "F-domain"):
        root = folder_for(idx[name])
        test(name, (root / "failure.json").exists() and not (root / "manifest.json").exists())
    for name in ("A", "short", "clear"):
        test(name + " 无额外动作", stats(name)["changed"] == 0 and stats(name)["passed"])
    for suffix in ("", "-early", "-fixed", "-fixed-early"):
        for left, right in (("A", "B"), ("C", "D")):
            b, c = model(left + suffix), model(right + suffix)
            same = True
            for t in (0, 35, 55, 80, 100, 112, 159, 360):
                x, y = b.frame("hold", t), c.frame("hold", t)
                same &= all(np.array_equal(x[z], y[z]) for z in ("mask", "pose", "dni", "fd"))
                if "fixed" in suffix:
                    same &= np.array_equal(x["L"], y["L"])
            test(left + right + suffix + " 保持分支逐格隔离", same)
        test("A" + suffix + " 全程通过", stats("A" + suffix, "hold")["passed"])
        test("C" + suffix + " 原方案有预排补投", stats("C" + suffix, "hold")["added"] > 0)
    b = model("B")
    for mode in ("hold", "aps", "conservative"):
        x = b.frame(mode, 0)
        test(
            mode + " 共同初始状态",
            all(np.array_equal(x[k], b.frame("aps", 0)[k]) for k in ("fd", "L", "mask", "pose")),
        )
    bb = model("back")
    alt = model("strict")
    test(
        "限值切换与返回",
        all(
            np.array_equal(b.frame("aps", t)[k], bb.frame("aps", t)[k])
            for k in ("mask", "pose", "fd", "L", "dni")
            for t in (60, 112, 180)
        )
        and all(not np.array_equal(b.frame("aps", t)["L"], alt.frame("aps", t)["L"]) for t in (60, 112, 180)),
    )
    test(
        "时间不足", any("来不及" in d["reason"] for d in model("E-time").data["branches"]["aps"]["decisions"])
    )
    test(
        "E1 能力不足",
        any(
            d.get("capability") and not d["capability"]["passed"]
            for d in model("E-space").data["branches"]["aps"]["decisions"]
        ),
    )
    test(
        "收益门控",
        all(
            (stats(k)["gain_mwh"] is not None) == (stats(k)["passed"] and stats(k, "conservative")["passed"])
            for k in idx
            if not k.startswith("F-")
        ),
    )
    test(
        "B 仿真干预有效",
        stats("B")["passed"] and not stats("B", "hold")["passed"] and (stats("B")["gain_mwh"] or 0) > 0,
    )
    if "G" in idx:
        bkg = b.data["branches"]["aps"]["inventory"]
        gkg = model("G").data["branches"]["aps"]["inventory"]
        test("同镜单五档复核有区分度", len(bkg) == 5 and not all(x["passed"] for x in bkg))
        test(
            "五档联合调度",
            len(gkg) == 5
            and all(x["passed"] for x in gkg)
            and stats("G")["passed"]
            and stats("G")["changed"] >= stats("B")["changed"],
        )
    for bad in ("id", "branch", "hash"):
        try:
            if bad == "branch":
                b.data["branches"]["aps"]["branch"] = "hold"
                Scene(b.data)
            else:
                load_scene(
                    folder_for(idx["B"]),
                    idx["A"] if bad == "id" else idx["B"],
                    "bad" if bad == "hash" else None,
                )
        except ValueError:
            test("F 错配拦截 " + bad, True)
        else:
            test("F 错配拦截 " + bad, False)
    rows = []
    for k, times in (
        ("B", [0, 51, 82, 83, 100, 112, 157, 158, 360]),
        ("strict", [60, 112, 180]),
        ("back", [60, 112, 180]),
        ("combined", [60, 113, 180]),
        ("custom", [57, 84, 139]),
    ):
        rows.extend(direct(folder_for(idx[k]), times))
        csv_out(folder / "direct.csv", rows)
    if "G" in idx:
        rows.extend(direct(folder_for(idx["G"]), [90.0, 97.75, 98.0, 112.0, 142.75, 143.0, 360.0]))
        csv_out(folder / "direct.csv", rows)
    test("直接累加与压缩极值一致", len(rows) >= 21)
    write(folder / "checks.json", tests)
    if not all(tests.values()):
        raise AssertionError([k for k, v in tests.items() if not v])
    return tests


if __name__ == "__main__":
    import sys

    from .resources import limit

    limit()
    path = perform(sys.argv[1] if len(sys.argv) > 1 else None)
    print(path)
    audit(path)
