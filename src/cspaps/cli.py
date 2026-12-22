"""Command line interface: ``cspaps <command> CASE.yaml [options]``.

Exit codes: 0 = done, 2 = invalid command or infeasible APS result.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from . import workflows as wf
from .config import load_case

BAD_STATUS = {"infeasible", "uniformity_infeasible", "capacity_shortfall", "constraint_violation", "missed_losses",
              "incomplete", "proven_infeasible", "no_feasible_found"}


def _print(result: dict) -> int:
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False, default=str))
    for label, path in result["files"].items():
        print(f"  {label}: {path}")
    print(f"  run folder: {result.get('run_dir')}")
    status = result["summary"].get("status")
    if status in BAD_STATUS:
        print(f"STATUS: {status}", file=sys.stderr)
        return 2
    return 0


_TRACKER = None


def _progress(msg, total=None) -> None:
    """Progress line with the stage's percentage and remaining time (``progress.ProgressTracker``)."""
    global _TRACKER
    from .progress import ProgressTracker, cli_line

    if _TRACKER is None:
        _TRACKER = ProgressTracker()
    _TRACKER(msg, total)
    print(cli_line(_TRACKER.state()), file=sys.stderr, flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cspaps", description="Heliostat aim-point strategy (APS) simulation and verification")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, help_):
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("case", help="case YAML file")
        sp.add_argument("--out", default="results", help="output folder (default: results)")
        sp.add_argument("--gpus", default=None,
                        help="GPUs to use: a number (0 = CPU only, 'all' = every visible GPU) or ids like 0,2,5 "
                             "(turns the GPU backend on; needs CuPy)")
        sp.add_argument("--workers", type=int, default=None,
                        help="parallel worker processes (-1 = all usable CPUs; default: the case / the depth)")
        return sp

    for name, help_ in [("snapshot", "one instant: efficiency breakdown + flux map (default: centre aiming)"),
                        ("aps", "control engine, one instant: optimise and verify aim points")]:
        sp = add(name, help_)
        sp.add_argument("--time", required=True, help='local time, e.g. "2025-06-21 13:40"')
        sp.add_argument("--method", choices=["center", "kfactor", "greedy", "milp", "subfield"], default=None)
        sp.add_argument("--dni", type=float, default=None, help="uniform DNI override (W/m2)")
        sp.add_argument("--dni-map", default=None, help="CSV x,y,dni: measured DNI at the heliostats")
        sp.add_argument("--forecast-dni-map", default=None, help="CSV x,y,dni: highest DNI expected before the next update")
        sp.add_argument("--prev-aims", default=None, help="aims CSV of the last executed plan (matched by id)")
        if name == "aps":
            sp.add_argument("--afd", nargs="+", help="Hami V3 AFD scenarios, e.g. S3-P0 S1-P3")
            _move_args(sp)
            sp.add_argument("--mode", choices=["fast", "standard", "deep"], default=None,
                            help="depth: fast (one greedy pass) | standard (joint poses + rounding + gap) | "
                                 "deep (denser candidates, more rounds); see `cspaps advise`")
            sp.add_argument("--no-certify", action="store_true",
                            help="skip the optimality certificate (upper bound and relaxation rounding)")
            sp.add_argument("--weight", type=float, default=None,
                            help="uniformity weight lambda: maximise P_abs - lambda * A_H * std_H (enables uniformity)")
            sp.add_argument("--max-cv", type=float, default=None,
                            help="maximise P_abs subject to CV_2D <= this value (enables uniformity)")
    sp = add("aps-refine", "APS on nested, finer candidate grids: convergence of the certified optimum")
    sp.add_argument("--time", required=True)
    sp.add_argument("--azimuth-span", type=float, help="maximum azimuth offset in either direction (deg)")
    sp.add_argument("--dni-map", help="CSV x,y,dni for the fixed field")
    sp.add_argument("--weight", type=float, help="uniformity weight for all candidate grids")
    sp.add_argument("--levels", default="3x7,5x13,9x25", help="azimuth x height candidates per level, e.g. 3x7,5x13")
    sp = add("pareto", "power vs uniformity trade-off over the weight lambda (with optimality gaps)")
    sp.add_argument("--time", required=True)
    sp.add_argument("--lambdas", type=float, nargs="*", default=None)
    sp.add_argument("--dni-map", default=None)
    sp.add_argument("--no-certify", action="store_true")
    sp.add_argument("--prev-aims", default=None, help="aims CSV of the plant's working state: every point starts from it")
    _move_args(sp)
    sp = add("realtime", "compute a dynamic APS replay under cloud shadows")
    sp.add_argument("--time", help="Hami local start time, e.g. 2026-06-21 13:42")
    sp.add_argument("--dni", type=float, help="Hami initial DNI in W/m²")
    sp.add_argument("--panel", help="Hami sector to control, E1–E8 or W1–W8")
    sp.add_argument("--afd", nargs="+", help="Hami V3 AFD scenarios, e.g. S3-P0 S1-P3")
    sp = add("validation-suite", "ray-trace checks: low sun, cloud edge, high-load mixed aiming, near the flux limit")
    sp.add_argument("--states", nargs="*", default=None,
                    choices=["low_sun", "cloud_edge", "mixed_high_load", "near_limit"])
    sp.add_argument("--rays", type=int, default=None, help="MCRT rays per heliostat (default mcrt.rays_per_heliostat)")
    sp.add_argument("--seeds", type=int, default=None, help="independent MCRT seeds (default mcrt.n_seeds)")
    sp.add_argument("--no-soltrace", action="store_true", help="skip the SolTrace export of every plan")
    sp = add("solver-benchmark", "compare APS solvers under the same time budget")
    sp.add_argument("--part", choices=["inner"], default="inner", help=argparse.SUPPRESS)
    sp.add_argument("--states", type=int, default=6, help="number of APS test states")
    sp.add_argument("--budget", type=float, default=60.0, help="wall-time budget per method (s)")
    sp.add_argument("--limit-factor", type=float, default=None, help="scale every flux limit (make them bind)")
    sp.add_argument("--weight", type=float, default=None, help="inner lambda_APS (default: the case's)")
    sp = add("advise", "which algorithm depth fits the field size and the time budget (fast / standard / deep)")
    sp.add_argument("--task", choices=["aim"], default="aim")
    sp.add_argument("--budget-min", type=float, default=15.0, help="time budget per run, minutes")
    sp.add_argument("--heliostats", type=int, default=None, help="what-if: number of heliostats instead of the case's")
    sp = add("calibrate", "measure the time model of the algorithm depths on this computer")
    sp.add_argument("--sizes", type=int, nargs="+", default=[400, 1200], help="field sizes to time (heliostats)")
    sp = add("cloud-compare", "one instant before / after a cloud: keep the plan vs re-solve APS")
    sp.add_argument("--time", required=True)
    sp.add_argument("--clouds", type=int, default=2, help="number of cloud shadows")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--radius", type=float, nargs=2, default=[60.0, 140.0])
    sp.add_argument("--transmittance", type=float, nargs=2, default=[0.1, 0.35])
    sp = add("uniformity", "power vs uniformity (CV) curve and edge-band bound at one instant")
    sp.add_argument("--time", required=True)
    sp.add_argument("--eps", type=float, nargs="*", default=None, help="CV targets (default: around the greedy CV)")
    sp.add_argument("--exact", action="store_true", help="also solve the exact MISOCP with SCIP (small problems)")
    sp = add("validate", "Monte-Carlo ray tracing check of the analytic model")
    sp.add_argument("--time", required=True)
    sp.add_argument("--rays", type=int, default=None, help="rays per heliostat")
    sp.add_argument("--seeds", type=int, default=None, help="independent realisations")
    sp.add_argument("--method", choices=["center", "kfactor", "greedy"], default="center")
    sp.add_argument("--convergence", type=int, nargs="*", default=None, help="ray counts for a convergence table")
    sp = add("soltrace-export", "export a benchmark case + PySolTrace driver for a SolTrace comparison")
    sp.add_argument("--time", required=True)
    sp.add_argument("--method", choices=["center", "kfactor", "greedy"], default="center")
    sp.add_argument("--rays", type=int, default=None)
    sp.add_argument("--seeds", type=int, default=None)
    add("shading-check", "check shading/blocking screening against brute force")
    sp = add("fetch-weather", "download hourly DNI for the case's site from NASA POWER (writes CSV + case copy)")
    sp.add_argument("--year", type=int, default=None, help="calendar year for the weather file")
    sp = sub.add_parser("engine", help="online control engine as a JSON-lines service on stdin/stdout")
    sp.add_argument("case")
    sp = sub.add_parser("gui", help="open Hami APS or the APS interface for a specified case")
    sp.add_argument("case", nargs="?", default=None)
    sp.add_argument("--port", type=int, help="browser port (default for Hami: 8765)")
    sp.add_argument("--gpus", default=None,
                    help="GPUs the interface starts with: a number, ids like 0,2,5, 0 (CPU only) or 'all' "
                         "(changeable in the sidebar under 计算资源)")
    sp.add_argument("--workers", type=int, default=None, help="parallel worker processes the interface starts with")
    return p


def _safe_console() -> None:
    """Never fail on printing: a Windows console or a redirected stdout may use a code page (cp936, cp1252)
    that cannot encode every character of a result (e.g. Chinese labels, superscripts, Greek letters)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):  # replaced streams (pytest capture, IDE consoles)
            pass


def _move_args(sp) -> None:
    sp.add_argument("--initial-aim", choices=["spread", "center", "none", "kfactor"], default=None,
                    help="initial plan without --prev-aims: spread (balanced over the height, lowest peak), center (hotspot at mid-height), none (every mirror on its own best aim); default from the case: spread")
    sp.add_argument("--move-penalty", type=float, default=None,
                    help="power fraction a mirror must gain per metre of aim shift from its initial aim (default 0.001)")
    sp.add_argument("--max-shift", type=float, default=None, help="hard limit of the aim shift from the initial state (m)")
    sp.add_argument("--max-rotation", type=float, default=None, help="hard limit of the mirror rotation (deg)")


def _hami_run(args, case, parser):
    """Use the sector controller for the plant YAML, including the static comparison."""
    from datetime import datetime

    from . import hami_dashboard, hami_study

    unsupported = [name for name in ("method", "initial_aim", "move_penalty", "max_shift", "max_rotation",
                                     "mode", "dni_map", "prev_aims", "forecast_dni_map", "weight", "max_cv")
                   if getattr(args, name, None) is not None]
    if unsupported or getattr(args, "no_certify", False):
        parser.error("哈密一期按扇区求解并复核 AFD 与串联盐路。请使用 --time、--dni 或动态调度的 --panel。")
    if Path(args.case).resolve() == hami_dashboard.LAYOUT.with_name("case.yaml"):
        hami_dashboard.ensure_layout()
    panel = args.panel if getattr(args, "panel", None) is not None else "E2"
    if panel not in hami_dashboard.PANELS:
        parser.error("请选择 E1–E8 或 W1–W8 中的一个调度扇区。")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out = Path(args.out).resolve() / "hami_aps" / "runs" / stamp
    dynamic = args.command == "realtime"
    if getattr(args,"afd",None):
        from .hami_v3.baseline import bootstrap
        from .hami_v3.common import CASE, sha
        from .hami_v3.jobs import batch
        bootstrap()
        if sha(args.case)!=sha(CASE) or sha(case.resolve(case.field.layout_file))!=sha(CASE.with_name("layout.csv")):
            parser.error("当前输入与冻结的 B00 镜场或配置不同，请先核对版本。")
        root=Path(args.out).resolve()/"hami_v3"/"runs"
        rows=batch(dict(scenarios=args.afd,time=args.time or hami_study.DEFAULT_TIME,
                        dni=hami_study.DEFAULT_DNI if args.dni is None else args.dni,
                        panel=panel,mode="dynamic" if dynamic else "static"),root)
        print(root/rows[0]["experiment"].rsplit("-",1)[0])
        return int(any("error" in r for r in rows))
    hami_study.solve(args.case, out, time=args.time or hami_study.DEFAULT_TIME,
                     dni=hami_study.DEFAULT_DNI if args.dni is None else args.dni,
                     panel=panel, phase="all" if dynamic else "static")
    if dynamic:
        hami_dashboard.export(out, layout=case.resolve(case.field.layout_file))
    print(f"哈密 APS · {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    global _TRACKER
    _safe_console()
    from .memguard import prefer_oom_kill

    prefer_oom_kill(500)  # out of memory: end this calculation (its workers first), not the desktop
    from .progress import ProgressTracker

    _TRACKER = ProgressTracker()  # elapsed / remaining times count from the start of this command
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "gui":
        from . import hami_dashboard

        project_case = hami_dashboard.LAYOUT.with_name("case.yaml")
        # An editable checkout opens the same station from any working directory.
        use_hami = Path(args.case).resolve() == project_case if args.case else project_case.is_file()
        if use_hami:
            hami_dashboard.open_project(port=args.port)
            return 0
        if args.gpus is not None:  # the Streamlit process inherits the environment
            from .backend import set_resources

            set_resources([int(v) for v in str(args.gpus).split(",") if v.strip()] if "," in str(args.gpus)
                          else args.gpus)
        if args.workers is not None:
            os.environ["CSPAPS_WORKERS"] = str(int(args.workers))
        app = Path(__file__).with_name("gui_app.py")
        cmd = [sys.executable, "-m", "streamlit", "run", str(app),
               "--theme.base", "light", "--theme.primaryColor", "#14806f", "--theme.backgroundColor", "#f4f6f6",
               "--theme.secondaryBackgroundColor", "#eef2f1", "--theme.textColor", "#16232b",
               "--browser.gatherUsageStats", "false"]
        if args.port is not None:
            cmd += ["--server.port", str(args.port)]
        cmd.append("--")
        if args.case:
            cmd += ["--case", str(Path(args.case).resolve())]
        return subprocess.call(cmd)
    if getattr(args, "gpus", None) is not None:
        from .backend import set_resources

        g = args.gpus
        set_resources([int(v) for v in str(g).split(",") if v.strip()] if "," in str(g) else g)
    case = load_case(args.case)
    if case.name == "hami_phase1":
        if args.command in ("snapshot", "aps", "realtime"):
            return _hami_run(args, case, parser)
        parser.error("哈密一期请使用 gui、aps 或 realtime，以联动校核逐格 AFD 和两条交叉串联盐路。")
    if getattr(args,"afd",None):
        parser.error("--afd 仅适用于哈密一期镜场。")
    if args.command == "realtime" and any(v is not None for v in (args.time, args.dni, args.panel)):
        parser.error("其他算例请在 YAML 的 realtime 分组配置回放工况。")
    if args.command == "engine":
        wf.engine_service(case, sys.stdin, lambda s: (sys.stdout.write(s + "\n"), sys.stdout.flush()))
        return 0
    out = args.out
    if getattr(args, "mode", None):
        from .advisor import _field_size, apply_mode

        case = apply_mode(case, "aim", args.mode, workers=args.workers, n=_field_size(case, "aim"))
        _progress(f"depth: {args.mode} (aim)")
    if getattr(args, "workers", None) is not None:
        os.environ["CSPAPS_WORKERS"] = str(args.workers)
    for arg, field in (("initial_aim", "initial_aim"), ("move_penalty", "move_penalty_per_m"),
                       ("max_shift", "max_aim_shift_m"), ("max_rotation", "max_rotation_deg")):
        if getattr(args, arg, None) is not None:  # initial state and mirror moves of single-instant runs
            setattr(case.aps, field, args.__dict__[arg])
    if args.command in ("aps", "pareto"):
        from .config import _validate

        _validate(case)  # the overrides above obey the same rules as the YAML
    if args.command == "advise":
        from .advisor import recommend

        rec = recommend(case, args.task, 60.0 * args.budget_min, workers=args.workers, n=args.heliostats)
        print(json.dumps(rec, indent=2, ensure_ascii=False, default=str))
        return 0
    if args.command == "calibrate":
        from .advisor import calibrate, calibration_path

        cal = calibrate(case, sizes=args.sizes, progress=_progress)
        print(json.dumps({"written": str(calibration_path()), "aim": cal.aim,
                          "measured": cal.measured}, indent=2, ensure_ascii=False))
        return 0
    if args.command in ("snapshot", "aps"):
        method = args.method or ("center" if args.command == "snapshot" else case.aps.method)
        certify = None
        if args.command == "aps":
            if args.weight is not None:
                case.uniformity.enabled, case.uniformity.mode, case.uniformity.weight = True, "weighted", args.weight
            if args.max_cv is not None:
                case.uniformity.enabled, case.uniformity.mode, case.uniformity.max_cv = True, "cv_limit", args.max_cv
            certify = False if args.no_certify else None
        res = wf.task_aim(case, out, args.time, method=method, dni=args.dni, dni_map=args.dni_map,
                          forecast_dni_map=args.forecast_dni_map, prev_aims=args.prev_aims, tag=args.command,
                          certify=certify, progress=_progress)
    elif args.command == "aps-refine":
        levels = [tuple(int(v) for v in lv.lower().split("x")) for lv in args.levels.split(",") if lv.strip()]
        if args.weight is not None:
            if not 0 <= args.weight < float("inf"):
                raise ValueError("weight must be finite and nonnegative")
            case.uniformity.enabled, case.uniformity.mode, case.uniformity.weight = True, "weighted", args.weight
        res = wf.task_aps_refinement(case, out, args.time, levels=levels, progress=_progress,
                                     azimuth_span=args.azimuth_span, dni_map=args.dni_map)
    elif args.command == "pareto":
        res = wf.task_pareto(case, out, args.time, lambdas=args.lambdas, dni_map=args.dni_map,
                             certify=not args.no_certify, progress=_progress, prev_aims=args.prev_aims)
    elif args.command == "realtime":
        res = wf.task_realtime(case, out, progress=_progress)
    elif args.command == "fetch-weather":
        res = wf.task_fetch_weather(case, out, year=args.year)
    elif args.command == "cloud-compare":
        res = wf.task_cloud_compare(case, out, args.time, n_clouds=args.clouds, seed=args.seed,
                                    radius_m=tuple(args.radius), transmittance=tuple(args.transmittance),
                                    progress=_progress)
    elif args.command == "uniformity":
        res = wf.task_uniformity(case, out, args.time, eps_values=args.eps, exact=args.exact)
    elif args.command == "validate":
        res = wf.task_validate(case, out, args.time, rays=args.rays, method=args.method, seeds=args.seeds,
                               convergence_rays=args.convergence)
    elif args.command == "soltrace-export":
        res = wf.task_soltrace_export(case, out, args.time, args.method, args.rays, args.seeds)
    elif args.command == "shading-check":
        res = wf.task_shading_check(case, out)
    elif args.command == "validation-suite":
        res = wf.task_validation_suite(case, out, keys=args.states, rays=args.rays, seeds=args.seeds,
                                       soltrace=not args.no_soltrace, progress=_progress)
    elif args.command == "solver-benchmark":
        res = wf.task_solver_benchmark(case, out, args.part, args.states, args.budget,
                                       limit_factor=args.limit_factor, lam_aps=args.weight, progress=_progress)
    else:  # pragma: no cover
        raise AssertionError(args.command)
    return _print(res)


if __name__ == "__main__":
    raise SystemExit(main())
