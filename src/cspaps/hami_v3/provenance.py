"""Collect a source and input record before creating a new B00 baseline."""
from __future__ import annotations

from datetime import datetime, timezone
import importlib.metadata as packages
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from threadpoolctl import threadpool_info

from .common import ROOT, OUT, CASE, write_json, sha


def freeze():
    base = OUT / "cases" / "B00"
    if (base / "environment.json").exists():
        return

    def git(*arguments):
        env = {k:v for k,v in os.environ.items() if k != "GIT_CONFIG_COUNT"}
        try:
            return subprocess.check_output(["git", *arguments], env=env, cwd=ROOT, stderr=subprocess.DEVNULL)
        except (subprocess.CalledProcessError, OSError):
            return b""

    status = git("status", "-sb", "-uall").decode("utf8", errors="replace")
    (base / "workspace.txt").write_text(status, encoding="utf8")
    (base / "tracked.patch").write_bytes(git("diff", "HEAD", "--binary"))
    for pat in ("pyproject.toml", "scripts/adapt_hami.py", "scripts/check_hami*.py",
                "src/cspaps/hami*.py", "src/cspaps/receiver.py", "src/cspaps/sun.py",
                "src/cspaps/data/hami/*.js", "src/cspaps/data/hami/*.html", "src/cspaps/data/hami/*.css"):
        for src in ROOT.glob(pat):
            dst = base / src.relative_to(ROOT)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")), cpu)
    write_json(base / "environment.json", dict(id="B00", time=datetime.now(timezone.utc).isoformat(),
        sha=git("rev-parse", "HEAD").decode().strip(), branch=git("branch", "--show-current").decode().strip(),
        status=status.splitlines(), platform=platform.platform(), cpu=cpu, logical_cpus=os.cpu_count(),
        python=sys.version, threadpools=threadpool_info(), solver="SciPy HiGHS", seed=20261218,
        dependencies={d.metadata["Name"]: d.version for d in packages.distributions() if d.metadata["Name"]},
        hashes={p.relative_to(base).as_posix():sha(p) for p in base.rglob("*") if p.is_file()}))
