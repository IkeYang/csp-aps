"""Run all pytest modules on the local CPU and combine their JUnit files.

Separate processes release optical caches after each module. GUI modules
share Streamlit history and run sequentially in a single batch.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as etree


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    root = Path(__file__).resolve().parents[1]
    out = Path(os.environ.get("HAMI_V3_OUT", root / "results/hami_v3")).expanduser().resolve()
    validation = Path(os.environ.get("HAMI_VALIDATION_DIR", out / "validation")).expanduser().resolve()
    parts = validation / "test-parts"
    parts.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HAMI_V3_OUT=str(out), CSPAPS_GPU="0", MPLBACKEND="Agg",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
               NUMBA_NUM_THREADS="1")
    names = sorted(f.relative_to(root) for f in (root / "tests").rglob("test_*.py"))
    if not names:
        raise RuntimeError("No test modules found")
    batches = [[p] for p in names if "gui" not in p.name]
    gui = [p for p in names if "gui" in p.name]
    if gui:
        batches.insert(0, gui)

    def run(paths):
        name = "-".join(paths[0].relative_to("tests").with_suffix("").parts)
        xml = parts / (name + ".xml")
        xml.unlink(missing_ok=True)  # never accept a previous run's output
        cmd = [sys.executable, "-m", "pytest", "-q", "--disable-warnings",
               "--junitxml=" + str(xml), *map(str, paths)]
        with xml.with_suffix(".log").open("w", encoding="utf8") as log:
            ret = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=root, env=env)
        print(name, ret.returncode, flush=True)
        return xml, ret.returncode

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(run, batches))
    suite = etree.Element("testsuites")
    for path, code in results:
        if not path.exists():
            missing = etree.SubElement(suite, "testsuite", name=path.stem, errors="1", tests="1")
            test = etree.SubElement(missing, "testcase", name="runner")
            etree.SubElement(test, "error", message=f"pytest returned {code} without JUnit output")
        else:
            suite.extend(etree.parse(path).iter("testsuite"))
    counts = {k: sum(int(s.get(k, "0")) for s in suite)
              for k in ("tests", "skipped", "errors", "failures")}
    etree.ElementTree(suite).write(validation / "project-junit.xml", encoding="utf-8", xml_declaration=True)
    (validation / "project-tests.log").write_text(
        f"{len(names)} files, {counts}\n" + "".join(
            f"{file.name}: {code}  {' '.join(map(str, paths))}\n"
            for (file, code), paths in zip(results, batches)), encoding="utf8")
    print(counts)
    return int(any(code for _, code in results) or counts["errors"] > 0 or counts["failures"] > 0)


if __name__ == "__main__":
    sys.exit(main())
