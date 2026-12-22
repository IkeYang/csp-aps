#!/usr/bin/env python3
"""Verify an internal Hami V5 ZIP and, optionally, match it to an installed trial.

Uses the standard library only. Nothing is extracted or run from the ZIP.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import stat
from zipfile import ZipFile


ROOT = "Hami-APS-V5/"
META = {"delivery-manifest.json", "SHA256SUMS"}
PRIVATE = {"runtime", "afd-test", "clips", "request.json", "__pycache__", ".git",
           ".venv", ".aps-v5", ".aps-blender", ".env"}


def digest(stream):
    h = sha256()
    for data in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(data)
    return h.hexdigest()


def audit(path, *, staging=False):
    with ZipFile(path) as archive:
        names = set()
        for info in archive.infolist():
            filename = info.filename
            name = filename.removeprefix(ROOT)
            parts = name.split("/")
            if (not filename.startswith(ROOT) or name in names or "\\" in name
                    or any(p in {"", ".", ".."} for p in parts)
                    or stat.S_ISLNK(info.external_attr >> 16)):
                raise ValueError(f"Unexpected or duplicate entry {filename}")
            if (PRIVATE.intersection(parts) or PurePosixPath(name).suffix in
                    {".sqlite", ".sqlite3", ".log", ".pyc", ".pyo", ".nbi", ".nbc", ".partial"}):
                raise ValueError(f"Runtime content in delivery {filename}")
            names.add(name)
        manifest = json.loads(archive.read(ROOT + "delivery-manifest.json"))
        raw = archive.read(ROOT + "SHA256SUMS")
        if manifest["staging"] is not staging or manifest["sha256"] != sha256(raw).hexdigest():
            raise ValueError("Wrong delivery type or invalid manifest digest")
        sums = {}
        for line in raw.decode("utf-8").splitlines():
            expected, name = line.split("  ", 1)
            if name in sums:
                raise ValueError(f"Repeated digest entry {name}")
            sums[name] = expected
        if names - META != set(sums) or manifest["files"] != len(sums):
            raise ValueError("ZIP inventory does not match the delivery manifest")
        # zipfile verifies CRC when reading each member through EOF, including
        # both metadata files above. Hash the same bytes in one bounded pass.
        for name, expected in sums.items():
            with archive.open(ROOT + name) as member:
                if digest(member) != expected:
                    raise ValueError(f"Digest mismatch {name}")
        report = dict(file=path.name, staging=staging, files=len(sums), crcChecked=len(names),
                      bytes=path.stat().st_size, inventorySha256=manifest["sha256"],
                      jobs=len(manifest["renderJobs"]), prebuiltRuns=manifest["prebuiltRuns"],
                      illustrations=sum(k.startswith("examples/") and k.endswith(".png") for k in sums),
                      wheels=sum(k.startswith("vendor/") and k.endswith(".whl") for k in sums))
    with path.open("rb") as stream:
        report["sha256"] = digest(stream)
    return report, sums


def verify(path, *, staging=False, candidate=None):
    report, entries = audit(path, staging=staging)
    if candidate is not None:
        trial, baseline = audit(candidate, staging=True)
        changed = sorted(name for name in set(entries) | set(baseline)
                         if entries.get(name) != baseline.get(name))
        unexpected = [name for name in changed if not name.startswith(("docs/", "evidence/"))
                      and name not in {"README.md", "DELIVERY-NOTES.md"}]
        if unexpected:
            raise ValueError(f"Untested changes since trial installation {unexpected}")
        with ZipFile(path) as archive:
            record = json.loads(archive.read(ROOT + "evidence/offline-dni/candidate.json"))
        if record.get("passed") is not True or record["sha256"] != trial["sha256"]:
            raise ValueError("Candidate and installation record differ")
        report["candidate"] = dict(sha256=trial["sha256"], files=trial["files"],
                                   sameApplication=True, documentationAndEvidenceChanges=changed)
    report["passed"] = True
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--staging", action="store_true")
    group.add_argument("--candidate", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--write-sha", action="store_true", help="Write an adjacent .sha256 file")
    args = parser.parse_args()
    record = verify(args.archive, staging=args.staging, candidate=args.candidate)
    result = json.dumps(record, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.write_text(result, encoding="utf-8")
    if args.write_sha:
        args.archive.with_name(args.archive.name + ".sha256").write_text(
            f"{record['sha256']}  {args.archive.name}\n", encoding="utf-8")
    print(result, end="")
