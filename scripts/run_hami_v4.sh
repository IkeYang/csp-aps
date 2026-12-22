#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${HAMI_PYTHON:-.venv/bin/python}"
if [[ -z "${HAMI_PYTHON:-}" && -f .aps-v4/.hami-v4 ]]; then python_bin=".aps-v4/bin/python"; fi
if [[ -f .aps-blender/.hami-v4 ]]; then
  export HAMI_BLENDER_PYTHON="${HAMI_BLENDER_PYTHON:-$PWD/.aps-blender/bin/python}"
fi
if [[ ! -x "$python_bin" ]]; then python_bin="${HAMI_PYTHON:-python3}"; fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export CSPAPS_GPU=0 MPLBACKEND=Agg
exec "$python_bin" -u -m cspaps.hami_v4 "$@"
