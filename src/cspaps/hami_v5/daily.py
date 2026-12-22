"""Single-day static APS archive and bounded background solve for the V5 console."""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from datetime import date, datetime
from pathlib import Path
from threading import Lock

from ..hami_v4.day_export import SCHEMA
from ..hami_v4.spec import OUT, ROOT, digest, normalize, read, write
from . import afd, catalog
from .contract import iso
from .studio import atomic, verified_file

DAY = re.compile(r"DAY-[0-9]{8}-[0-9]{6}-[a-f0-9]{6}")
OPTIONS = frozenset(("date", "dni", "scenario", "scope", "mode", "flow", "buffer", "unavailable"))
SCENARIO = re.compile(r"S[1-5]-P[0-4]")


def path_for(identifier):
    if not isinstance(identifier, str) or not DAY.fullmatch(identifier):
        raise ValueError("单日计划编号无效")
    return OUT / "days" / identifier


def archive(identifier, validate=False):
    folder = path_for(identifier)
    day = read(folder / "result.json")
    if day["day_id"] != identifier or digest(day["rows"]) != day["digest"]:
        raise ValueError("单日计划明细与摘要不一致")
    target = folder / "schedule.zip"
    sealed = False
    if (folder / "schedule.sha.json").is_file() and target.is_file():
        seal = read(folder / "schedule.sha.json")
        sealed = seal["source"] == digest(dict(result=day, format=SCHEMA))
        if sealed and validate:
            s = target.stat()
            sealed = verified_file(str(target), seal["sha256"], s.st_mtime_ns, s.st_size)
    return day, sealed


def info(identifier):
    day, sealed = archive(identifier, validate=True)
    return dict({k: day[k] for k in ("day_id", "date", "scenario_id", "rows", "margin", "reference_count",
                                      "unresolved", "repairs", "target_met", "notice", "accepted")},
                sealed=sealed, **afd.settings(day["cfg"]),
                mode=day["cfg"]["mode"], referenceDni=day["cfg"]["dni"],
                flow=day["cfg"]["flow"], unavailable=day["cfg"]["unavailable"],
                optics=day["cfg"].get("optics","legacy"))


def archives():
    result = []
    for path in sorted((OUT / "days").glob("DAY-*"), reverse=True):
        if not (path / "result.json").is_file():
            continue
        try:
            day, sealed = archive(path.name)
            result.append(dict(id=path.name, date=day["date"], scenario=day["cfg"]["scenario"],
                               count=len(day["rows"]), accepted=day["accepted"], sealed=sealed))
        except (OSError, TypeError, KeyError, ValueError):
            continue
        if len(result) >= 40:
            break
    return result


def download(identifier, schedule=False):
    folder = path_for(identifier)
    day, sealed = archive(identifier, validate=schedule)
    if schedule and (not day["accepted"] or not sealed):
        raise ValueError("这份计算尚未通过复核或镜单归档未通过校验")
    return folder / ("schedule.zip" if schedule else "day.csv")


def configuration(request, model):
    if not isinstance(request, dict) or not OPTIONS <= set(request) <= OPTIONS.union(afd.FIELDS):
        raise ValueError("请填写单日 APS 所需输入")
    d, s = request["date"], request["scenario"]
    if not isinstance(d, str) or date.fromisoformat(d).isoformat() != d:
        raise ValueError("请使用有效的北京日期")
    if not isinstance(s, str) or not SCENARIO.fullmatch(s):
        raise ValueError("请选择模拟 AFD 档位与空间曲线")
    if request["mode"] not in ("single", "dual"):
        raise ValueError("请选择单点或双点瞄准")
    flow, blocked = request["flow"], request["unavailable"]
    if not isinstance(flow, list) or len(flow) != 2 or any(type(v) not in (int, float) for v in flow):
        raise ValueError("需要 A、B 两路的数值流量")
    if (not isinstance(blocked, list) or any(not isinstance(k, str) for k in blocked)
            or set(blocked) - set(model.s.kks)):
        raise ValueError("检修清单存在缺失或无法确认的 KKS")
    for key in ("buffer", "dni"):
        if type(request[key]) not in (int, float) or not math.isfinite(request[key]):
            raise ValueError("DNI 与点间预留须为有限数值")
    if not 0 <= request["buffer"] <= 50:
        raise ValueError("点间预留范围为 0 至 50 kW/m²")
    inherited = {k: model.cfg[k] for k in ("inventory", "delay")}
    limits = afd.checked({k: request[k] if k in request else model.cfg[k] for k in afd.FIELDS})
    cfg, _ = normalize(dict(
        **inherited, **limits, time=f"{d}T13:42:00+08:00", dni=request["dni"],
        flow=flow, mode=request["mode"], unavailable=sorted(set(blocked)),
        source="synthetic", optics="joint-rect/1", initial="steady", weather="clear", pump="constant", dispatch="E1"))
    return cfg, float(request["buffer"])


def status(folder, **changes):
    target = folder / "status.json"
    data = read(target) if target.exists() else {}
    data.update(changes, updated=iso(time.time()))
    atomic(target, data)
    return data


class DailyJobs:
    def __init__(self, state, scoped=True):
        self.root = Path(state) / "day-jobs"
        self.trials = Path(state) / "afd-jobs"
        self.trials.mkdir(parents=True, exist_ok=True)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = Lock()
        self.scoped = scoped and bool(shutil.which("systemd-run"))
        self.running = None

    def _raw_jobs(self, trials):
        folders = self.trials.glob("AFD-*") if trials else self.root.glob("DAY-*")
        for folder in sorted(folders, reverse=True):
            try:
                row = read(folder / "status.json")
                if row.get("id") == folder.name:
                    yield folder, row
            except (OSError, ValueError):
                pass

    def _reap(self):
        # Both callers hold self.lock. A second submit may precede the next poll.
        if self.running is None:
            return
        folder, child = self.running
        if child.poll() is None:
            return
        row = read(folder / "status.json")
        if row["state"] in ("queued", "running"):
            status(folder, state="failed", message="本次计算已退出，请查看本地作业日志")
        self.running = None

    def listing(self, trials=False):
        with self.lock:
            self._reap()
            return [r for _, r in list(self._raw_jobs(trials))[:30]]

    def submit(self, request, model):
        cfg, buffer = configuration(request, model)
        return self._submit(dict(cfg=cfg, buffer=buffer))

    def submit_trial(self, request):
        if not isinstance(request, dict) or not isinstance(request.get("case"), str):
            raise ValueError("请选择带光热归档的来源案例")
        source = catalog.scene(request["case"], self.trials)
        cfg = afd.trial_settings(request, source)
        return self._submit(dict(cfg=cfg, parent=request["case"], sha=source.signature))

    def _submit(self, params):
        trial = "parent" in params
        cfg = params["cfg"]
        with self.lock:
            self._reap()
            if self.running is not None:
                raise ValueError("已有一个后台 APS 计算，完成后可提交新的试算或日计划")
            id_ = "DAY-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
            if trial:
                id_ = id_.replace("DAY-", "AFD-").upper()
            folder = (self.trials if trial else self.root) / id_
            folder.mkdir()
            write(folder / "input.json", params)
            queued = status(folder, id=id_, date=cfg["time"][:10], scenario=cfg["scenario"],
                            state="queued", message="准备重算静态镜单与动态 APS" if trial else "准备后台单日计算",
                            **(dict(parent=params["parent"], title=afd.title(cfg), weather=cfg["weather"],
                                    pump=cfg["pump"], modifier=cfg["modifier"]) if trial else {}))
            options = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1",
                       "MKL_NUM_THREADS": "1", "BLIS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
                       "PYTHONPATH": str(ROOT / "src"), "HAMI_V4_WORKERS": "4"}
            if trial:
                options["HAMI_V4_OUT"] = str(folder.resolve())
            elif "HAMI_V4_OUT" in os.environ:
                options["HAMI_V4_OUT"] = os.environ["HAMI_V4_OUT"]
            command = [sys.executable, "-u", "-m", "cspaps.hami_v5.daily", str(folder)]
            if self.scoped:
                command = ["systemd-run", "--user", "--quiet", "--collect", "--wait", "--pipe",
                           "--unit=hami-v5-day-" + id_.removeprefix("DAY-"), "--working-directory=" + str(ROOT),
                           "--property=CPUQuota=350%", "--property=MemoryHigh=12G", "--property=MemoryMax=15G",
                           "--property=Nice=10", *[f"--setenv={k}={v}" for k, v in options.items()], *command]
            elif shutil.which("nice"):
                command = ["nice", "-n", "10", *command]
            try:
                with (folder / "worker.log").open("ab") as log:
                    child = subprocess.Popen(command, cwd=ROOT, env={**os.environ, **options},
                                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    self.running = (folder, child)
            except OSError:
                return status(folder, state="failed", message="无法启动本机 APS 作业")
            return queued


def run(folder):
    from ..hami_v4.day import run_day
    from ..hami_v4.day_export import schedule_zip
    from ..hami_v4.resources import limit

    limit()
    params = read(folder / "input.json")
    if afd.TRIAL.fullmatch(folder.name):
        from ..hami_v4.archive import run as run_trial
        from ..hami_v4.resources import ensure_capacity

        status(folder, state="running", message="校验工况与限值")
        try:
            if OUT != folder.resolve():
                raise ValueError("试算目录未隔离")
            ensure_capacity(folder, 1.)
            result = run_trial(params["cfg"], lambda label: status(folder, message=label),
                               identifier=folder.name, name="V5/" + params["parent"])
            status(folder, state="complete", message="全场光热复核结束，已封存三种策略",
                   elapsed=result["elapsed"], passed=result["summary"]["aps"]["passed"],
                   scenarioId=result["scenario_id"])
        except (ValueError, MemoryError, TimeoutError) as exc:
            status(folder, state="failed", message=str(exc)[:240])
            raise
        except Exception:
            status(folder, state="failed", message="试算未完成，请查看本机作业日志")
            raise
        return
    status(folder, state="running", message="校验日计划输入")
    try:
        out = run_day(params["cfg"], lambda label: status(folder, message=label), name=folder.name,
                      buffer=params["buffer"])
        if out["accepted"]:
            status(folder, message="封存逐镜镜单并校验摘要")
            schedule_zip(folder.name)
        status(folder, state="complete" if out["accepted"] else "infeasible",
               message="静态日计划已通过并归档" if out["accepted"] else "点间仍有未通过的时刻，已记录诊断",
               count=len(out["rows"]), unresolved=out["unresolved"])
    except MemoryError as exc:
        status(folder, state="failed", message=str(exc))
        raise
    except Exception:
        status(folder, state="failed", message="静态日计划计算失败，请核对输入或本地日志")
        raise


if __name__ == "__main__":
    run(Path(sys.argv[1]))
