#!/usr/bin/env bash
# Reproducible CPU execution. All generated files stay in the selected local study.
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${HAMI_PYTHON:-.venv/bin/python}"
if [[ ! -x "$python_bin" ]]; then
  python_bin="${HAMI_PYTHON:-python3}"
fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export CSPAPS_GPU=0 MPLBACKEND=Agg
job="${1:-minimal}"
if (($#)); then shift; fi
case "$job" in
  gui) exec "$python_bin" -m cspaps.hami_dashboard "$@" ;;
  project-test) exec "$python_bin" scripts/check_hami_v3_project.py "$@" ;;
  bundle) exec "$python_bin" -m cspaps.hami_v3.bundle "$@" ;;
  test)
    dest="${HAMI_V3_OUT:-results/hami_v3}/validation"
    mkdir -p "$dest"
    "$python_bin" -m pytest -q tests/test_*hami*.py --junitxml="$dest/junit.xml" "$@" 2>&1 | tee "$dest/pytest.log"
    ;;
  five) exec "$python_bin" -u -m cspaps.hami_v3 run --scenario S1-P3 S2-P3 S3-P3 S4-P3 S5-P3 "$@" ;;
  figures) exec "$python_bin" -u -m cspaps.hami_v3.figures "$@" ;;
  *) exec "$python_bin" -u -m cspaps.hami_v3 "$job" "$@" ;;
esac
