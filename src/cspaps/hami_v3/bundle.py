"""Build a local meeting archive from a published report and checked assets."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from .common import OUT, ROOT, sha


def checked_file(base: Path, name: str) -> Path:
    path = (base / name).resolve()
    if not path.is_relative_to(base.resolve()) or not path.is_file():
        raise ValueError(f"清单中的本地文件不可用 {name}")
    return path


def build(out: Path = OUT):
    out = out.resolve()
    report = (out / "report.html").read_text(encoding="utf8")
    links = set(re.findall(r'(?:href|src)="(?!#)([^"]+)"', report))
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf8"))
    for base, section in ((ROOT, "source_sha256"), (out, "input_sha256"), (out, "result_sha256")):
        for name, value in manifest[section].items():
            if sha(checked_file(base, name)) != value:
                raise ValueError(f"版本清单与当前文件不同，请先核对后再生成报告 {name}")

    # Exclude user run history, raw project documents, working copies and caches.
    files = links | {"report.html", "manifest.json"}
    for pattern in ("*.csv", "*.csv.gz", "afd_presets.yaml", "baseline_summary.json",
                    "figures/*.pdf", "figures/*.png", "cases/hami_v3/*", "cases/sweep.json",
                    "cases/greedy_scopes.json", "B00-original/case.json", "validation/*.csv",
                    "validation/*.xml", "validation/browser_*.json", "E1/E1-B00/*",
                    "static/*/static.npz", "static/*/config.json", "static/*/summary.json"):
        files.update(p.relative_to(out).as_posix() for p in out.glob(pattern) if p.is_file())
    for name in sorted(links):
        if name.endswith("/replay.html"):
            # Include a ready-to-read data table beside each standalone viewer.
            folder = checked_file(out, name).parent
            for file in ("grids.csv", "inventory.csv", "batches.csv", "decisions.csv",
                         "event_grids.csv", "summary.json", "event.json"):
                if (folder / file).is_file():
                    files.add((folder / file).relative_to(out).as_posix())
    target = out / "Hami-APS-V3.zip"
    hashes = {}
    with TemporaryDirectory(dir=out) as temp:
        pending = Path(temp) / target.name
        with ZipFile(pending, "w", compression=ZIP_DEFLATED, compresslevel=4) as archive:
            for name in sorted(files):
                path = checked_file(out, name)
                hashes[name] = sha(path)
                expected = manifest["result_sha256"].get(name)
                if expected and hashes[name] != expected:
                    raise ValueError(f"打包时文件已改变 {name}")
                archive.write(path, name)
            archive.writestr("SHA256SUMS", "".join(f"{v}  {k}\n" for k, v in hashes.items()))
        with ZipFile(pending) as archive:
            if not links.issubset(archive.namelist()):
                raise ValueError("报告含缺失的离线链接")
            for name, digest in hashes.items():
                with archive.open(name) as f:
                    h = hashlib.sha256()
                    for block in iter(lambda: f.read(1024 * 1024), b""):
                        h.update(block)
                    if h.hexdigest() != digest:
                        raise ValueError(f"压缩文件复核失败 {name}")
        pending.replace(target)
    print(f"{target}  {len(files)} files + SHA256SUMS, {len(links)} links, "
          f"{target.stat().st_size/2**20:.1f} MiB, sha256 {sha(target)}")
    return target


if __name__ == "__main__":
    build()
