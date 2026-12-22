"""Bounded background study. Only sealed local reports can be read by the browser."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from threading import Lock
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from ..hami_v3.common import sha
from ..hami_v4.spec import digest, normalize, read, write
from .studio import stamp, verified_file

ID = re.compile(r"ST-[a-f0-9]{12}")


def validated(root, model=None):
    root = Path(root)
    seal = read(root / "manifest.json")
    obj = read(root / "comparison.json")
    if (
        obj.get("schema") != "hami-comparison/1"
        or obj["experiment"] != seal["experiment"]
        or obj["experiment"] != digest(obj["inputs"])
        or not set(("input.json", "comparison.json", "comparison.csv", "cross-screen.csv", "quotas.npz"))
        <= set(seal["files"])
    ):
        raise ValueError("同工况记录缺失或签名不一致")
    for name, value in seal["files"].items():
        p = root / name
        if (
            p.is_symlink()
            or not p.resolve().is_relative_to(root.resolve())
            or p.suffix not in (".npz", ".csv", ".json", ".gz")
            or not p.is_file()
            or not verified_file(str(p), value, p.stat().st_mtime_ns, p.stat().st_size)
        ):
            raise ValueError("离线复算明细缺失或与归档不一致")
    sample = bool(os.getenv("HAMI_V5_SYNTHETIC"))
    if (obj["inputs"]["dataset"] == "synthetic") != sample:
        raise ValueError("合成与候选测绘来源不能交叉加载")
    if model is not None and (
        obj["inputs"].get("layoutSha256") != model.s.meta["layout_sha256"]
        or obj["inputs"]["mirrors"] != model.s.n
    ):
        raise ValueError("试验与当前镜表版本不一致或缺少坐标摘要，不能套用")
    return obj


def bundle(root, output):
    root = Path(root)
    validated(root)
    stage = output.with_suffix(".partial")
    with ZipFile(stage, "x", compression=ZIP_DEFLATED, compresslevel=2) as z:
        for name in ["manifest.json", *read(root / "manifest.json")["files"]]:
            z.write(
                root / name,
                arcname=name,
                compress_type=ZIP_STORED if name.endswith((".npz", ".gz")) else ZIP_DEFLATED,
            )
    stage.replace(output)
    return sha(output)


def worker(folder):
    from ..hami_v4.resources import limit
    from .study import execute

    limit()
    config = read(folder / "request.json")

    def update(note):
        stamp(folder, state="running", message=note)

    try:
        result = execute(folder / "study", progress=update, **config)
        update("独立重读输入与光斑版本")
        ziphash = bundle(folder / "study", folder / "comparison.zip")
        stamp(
            folder,
            state="complete",
            message="同工况复算完成，失败组与假设一并保留",
            duration=result["duration"],
            experiment=result["experiment"],
            asset=ziphash,
        )
    except Exception as exc:
        stamp(folder, state="failed", message=str(exc)[:240] or "计算失败")
        raise


class Studies:
    def __init__(self, state, reference=None, model=None):
        self.model = model
        self.home = Path(state) / "studies"
        self.home.mkdir(parents=True, exist_ok=True)
        self.reference = reference
        self.lock = Lock()
        self.child = None
        self.active = None

    def _refresh(self):
        if self.child is not None and self.child.poll() is not None:
            item = read(self.active / "status.json")
            if item["state"] in ("queued", "running"):
                stamp(self.active, state="failed", message="后台计算被中断，旧结果不作新判断")
            self.child = None

    def listing(self):
        with self.lock:
            self._refresh()
            items = []
            for f in self.home.glob("ST-*/status.json"):
                if ID.fullmatch(f.parent.name):
                    record = read(f)
                    if record["state"] in ("queued", "running") and (
                        self.child is None or self.active != f.parent
                    ):
                        record = dict(record, state="interrupted", message="上次进程中断，未发布结论")
                    items.append(record)
            items = sorted(items, key=lambda d: d["updated"], reverse=True)[:20]
            if self.reference:
                items.append(dict(id="baseline", state="complete", message="授权本地封存研究 · 只读"))
            return items

    def cancel(self, data):
        with self.lock:
            self._refresh()
            if (
                not isinstance(data, dict)
                or set(data) != {"id"}
                or self.child is None
                or data["id"] != self.active.name
            ):
                raise ValueError("此任务已结束或不是当前本机研究任务")
            return self._stop()

    def _stop(self):
        self.child.terminate()
        try:
            self.child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.child.kill()
            self.child.wait()
        self.child = None
        return stamp(self.active, state="cancelled", message="已停止本次复算，未发布未完成结果")

    def close(self):
        with self.lock:
            self._refresh()
            if self.child is not None:
                self._stop()

    def load(self, identifier, download=False):
        model = self.model() if self.model else None
        if self.model and model is None:
            raise ValueError("等待在用镜表版本核验")
        if identifier == "baseline" and self.reference:
            folder = Path(self.reference)
            report = validated(folder, model)
            out = folder / "comparison.zip"
            if download:
                if (
                    not (folder / "comparison.sha256").is_file()
                    or sha(out) != (folder / "comparison.sha256").read_text().strip()
                ):
                    raise ValueError("外部研究包缺少独立摘要")
                return out
            return report
        if not isinstance(identifier, str) or not ID.fullmatch(identifier):
            raise ValueError("复算编号无效")
        folder = self.home / identifier
        job = read(folder / "status.json")
        if job["id"] != identifier or job["state"] != "complete":
            raise ValueError("研究结果尚未就绪")
        report = validated(folder / "study", model)
        if report["experiment"] != job["experiment"]:
            raise ValueError("试验版本不匹配")
        if download:
            out = folder / "comparison.zip"
            if not verified_file(str(out), job["asset"], out.stat().st_mtime_ns, out.stat().st_size):
                raise ValueError("研究包摘要不符")
            return out
        return report

    def submit(self, data, model):
        if (
            model is None
            or not isinstance(data, dict)
            or set(data) != {"layoutId", "dni", "flow", "scenario"}
            or data["layoutId"] != model.geometry()["layoutId"]
        ):
            raise ValueError("请在当前已核验布局上重新发起同工况复算")
        cfg, _ = normalize({k: data[k] for k in ("dni", "flow", "scenario")})
        params = {k: cfg[k] for k in ("dni", "flow", "scenario")}
        params["unavailable"] = list(model.cfg["unavailable"])
        with self.lock:
            self._refresh()
            if self.child is not None:
                raise ValueError("已有同工况研究在计算")
            folder = self.home / ("ST-" + uuid.uuid4().hex[:12])
            folder.mkdir()
            write(folder / "request.json", params)
            queued = stamp(
                folder, id=folder.name, state="queued", message="准备独立计算进程", layout=data["layoutId"]
            )
            command = [sys.executable, "-u", "-m", "cspaps.hami_v5.research", str(folder.resolve())]
            if shutil.which("nice"):
                command = ["nice", "-n", "10", *command]
            env = {
                **os.environ,
                "HAMI_V4_OUT": str(folder.resolve()),
                "HAMI_V4_WORKERS": "3",
                "OMP_NUM_THREADS": "1",
                "NUMBA_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "CUDA_VISIBLE_DEVICES": "",
            }
            try:
                with (folder / "worker.log").open("ab") as log:
                    self.child = subprocess.Popen(
                        command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True
                    )
                self.active = folder
            except OSError:
                stamp(folder, state="failed", message="无法创建独立研究进程")
                raise
            return queued


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    worker(parser.parse_args().folder)
