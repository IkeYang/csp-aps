"""Offline Hami I APS command line entry points."""
import argparse
from pathlib import Path
import sys

from threadpoolctl import threadpool_limits
import yaml

from .common import OUT, ROOT


def main():
    p=argparse.ArgumentParser(description=__doc__)
    job=p.add_subparsers(dest="job",required=True)
    for cmd in ("baseline","scan","e1","events","audit","report","recovery","full","minimal","acceptance","recovery-ui","verify"):
        a=job.add_parser(cmd)
        if cmd in ("e1","events","recovery","verify","full"):
            a.add_argument("--workers",type=int,default=4)
    replay=job.add_parser("replay")
    replay.add_argument("experiment")
    a=job.add_parser("run")
    a.add_argument("--scenario",nargs="+",default=["S3-P0"])
    a.add_argument("--config",type=Path)
    a.add_argument("--time",default="2026-06-21 13:42")
    a.add_argument("--dni",type=float,default=800.)
    a.add_argument("--panel",default="E2")
    a.add_argument("--mode",choices=["static","dynamic"],default="static")
    a.add_argument("--delay",type=float,default=1.)
    a.add_argument("--strategy",choices=["D0","D1","D2","D3","D4"],default="D3")
    a.add_argument("--fixed-old",action="store_true")
    a.add_argument("--reference",help="prior run ID in --out (stress mode)")
    a.add_argument("--phase",type=float,default=-.001)
    a.add_argument("--ramp",type=float,default=0.)
    a.add_argument("--pump",type=float,default=.8)
    a.add_argument("--reserve",type=float,default=.4)
    a.add_argument("--permission",choices=["all","local","near"],default="all")
    a.add_argument("--lead",type=float,default=0.)
    a.add_argument("--high-pump",action="store_true")
    a.add_argument("--out",type=Path,default=OUT/"runs")
    args=p.parse_args()
    with threadpool_limits(limits=1):
        from .baseline import bootstrap, main as reproduce
        from .afd import preset
        from .jobs import batch
        if args.job in ("baseline","full"):
            reproduce()
        elif args.job not in ("report",):
            bootstrap()
        if args.job=="replay":
            from .acceptance import reconstruct
            if args.experiment.startswith("R-"):
                from .recovery_ui import rebuild
                print(rebuild(args.experiment))
            else:
                print(reconstruct(args.experiment))
        if args.job=="run":
            specs=[yaml.safe_load(args.config.read_text(encoding="utf8"))["afd"]] if args.config else args.scenario
            if args.fixed_old or args.reference:
                specs=[{**(preset(sp) if isinstance(sp,str) else sp),"initial_state":"fixed_old"} for sp in specs]
            rows=batch(dict(scenarios=specs,time=args.time,dni=args.dni,panel=args.panel,mode=args.mode,
                            reference=args.reference,options=dict(delay=args.delay,strategy=args.strategy,
                            phase=args.phase,ramp=args.ramp,pump=args.pump,reserve=args.reserve,lead=args.lead,
                            high_pump=args.high_pump,permission=args.permission)),args.out)
            return int(any("error" in r for r in rows))
        if args.job=="minimal":
            rows=batch(dict(scenarios=["S3-P0","S1-P3"],panel="E1"))
            return int(any("error" in r for r in rows))
        if args.job in ("scan","full"):
            from .sweep import sweep
            sweep()
        if args.job in ("e1","full"):
            from .e1 import run_e1
            run_e1(args.workers)
            from .height_audit import all_heights
            all_heights(args.workers)
        if args.job in ("events","full"):
            from .events import run_events
            run_events(args.workers)
        if args.job in ("audit","full"):
            from .audit import run_audits
            run_audits()
        if args.job in ("recovery","full"):
            from .recovery import run_recovery
            run_recovery(args.workers)
        if args.job in ("recovery-ui","full"):
            from .recovery_ui import build
            build()
        if args.job in ("acceptance","full"):
            from .acceptance import all_checks
            all_checks()
        if args.job in ("verify","full"):
            from .verify_archive import verify_all
            verify_all(args.workers)
        if args.job in ("report","full"):
            from .report import build_report
            build_report()
    return 0


if __name__=="__main__":
    sys.exit(main())
