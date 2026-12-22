"""Hami APS 4.0 command-line entry. All jobs use the same local scene exchange."""

from __future__ import annotations

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "job",
        nargs="?",
        default="gui",
        choices=[
            "gui",
            "run",
            "batch",
            "import",
            "day",
            "day-export",
            "render",
            "offline",
            "audit",
            "check",
            "sensitivity",
            "refine",
            "execute",
            "pace",
            "timeline",
            "slew",
        ],
    )
    parser.add_argument("id", nargs="?")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--case", default="")
    parser.add_argument("--trial", help="E1 重选时机对应的原分批试验编号")
    parser.add_argument("--pace", help="导出三维回放时指定的重排试验编号")
    parser.add_argument(
        "--day-buffer", type=float, default=0.0, help="日计划额外点间复核余量目标，kW/m²，0 表示只修正越线"
    )
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--output", type=Path)
    ns = parser.parse_args()
    from .resources import limit

    limit("video" if ns.job == "render" else "compute")
    from .archive import folder_for, run, standalone
    from .spec import OUT, case, clean, raw, read

    OUT.mkdir(exist_ok=True, parents=True)
    data = {**(case(ns.case) if ns.case else {}), **(read(ns.config) if ns.config else {})}
    if ns.job == "gui":
        from .server import serve

        serve(ns.port, ns.open)
    elif ns.job == "run":
        r = run(data, name=ns.case if not ns.config else None)
        print(r["id"], raw(clean(r["summary"])))
    elif ns.job == "batch":
        from .batch import perform

        if ns.case:
            parser.error("批量输入请使用 --config 文件")
        study = perform(data)
        print(study["id"], raw(study["rows"]))
    elif ns.job == "day":
        from .day import run_day

        r = run_day(data, buffer=ns.day_buffer)
        print(r["day_id"], r["reference_count"], r["unresolved"], r["margin"]["tight"], r["target_met"])
    elif ns.job == "audit":
        from .verify import audit, perform

        chosen = perform(ns.output)
        print(chosen)
        audit(chosen)
    elif ns.job == "sensitivity":
        from .sensitivity import perform

        print(perform(ns.output))
    elif ns.job == "check":
        from .verify import audit

        audit(Path(ns.id))
    elif not ns.id:
        parser.error("请提供运行编号")
    elif ns.job == "refine":
        from .refine import check

        print(raw(check(ns.id)["stats"]))
    elif ns.job == "execute":
        from .execution import evaluate

        trial = evaluate(ns.id, data)
        print(trial["trial"], raw(dict(branches=trial["branches"], gain_mwh=trial["gain_mwh"])))
    elif ns.job == "pace":
        from .paced import evaluate

        if not ns.trial or ns.config or ns.case:
            parser.error("请使用 pace 运行编号 --trial 分批试验编号，执行参数由分批记录继承")
        study = evaluate(ns.id, ns.trial)
        print(study["pace"],raw({k:study[k] for k in ("trial","requests","outcome","gain_mwh")}))
    elif ns.job == "timeline":
        from .timed_scene import create

        if not ns.trial or ns.config or ns.case:
            parser.error("请使用 timeline 运行编号 --trial 分批试验编号 [--pace 重排试验编号]")
        print(create(ns.id, ns.trial, ns.pace)["id"])
    elif ns.job == "slew":
        from .slew import create

        if ns.config or ns.case or ns.trial or ns.pace:
            parser.error("改瞄轨迹使用原事件已发指令，仅需传入 V4 主事件编号")
        print(create(ns.id)["id"])
    elif ns.job == "day-export":
        from .day_export import schedule_zip

        print(schedule_zip(ns.id, rebuild=True))
    elif ns.job == "import":
        from .legacy import import_run

        print(import_run(ns.id)["id"])
    elif ns.job == "offline":
        dest = ns.output or OUT / "exports" / (ns.id + ".html")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(standalone(folder_for(ns.id)), encoding="utf-8")
        print(dest)
    elif ns.job == "render":
        from .movie import render

        print(render({**data, "id": ns.id}, print))


if __name__ == "__main__":
    main()
