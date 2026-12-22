#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export HAMI_V5_GPU_OPTICS="${HAMI_V5_GPU_OPTICS:-auto}"
python_bin="${HAMI_PYTHON:-}"
if [[ -z "$python_bin" ]]; then
    for candidate in .aps-v5/bin/python .aps-v4/bin/python .venv/bin/python; do
        if [[ -x "$candidate" ]]; then python_bin="$PWD/$candidate"; break; fi
    done
fi
if [[ -x .aps-blender/bin/python ]]; then
    export HAMI_BLENDER_PYTHON="${HAMI_BLENDER_PYTHON:-$PWD/.aps-blender/bin/python}"
fi
if [[ ${HAMI_V5_COMPUTE_DEVICES+x} ]]; then
    export CUDA_VISIBLE_DEVICES="$HAMI_V5_COMPUTE_DEVICES"
fi
# Optional user-space libraries. This leaves the system NVIDIA installation
# and any other running process alone. A cache for a different kernel module
# release is ignored automatically.
cuda_library="${HAMI_V5_CUDA_LIBRARY:-}"
if [[ -z $cuda_library && -r /proc/driver/nvidia/version ]]; then
    nvidia_version="$(grep -oE '[0-9]{3}\.[0-9]+\.[0-9]+' /proc/driver/nvidia/version | head -n 1 || true)"
    if [[ -n $nvidia_version ]]; then
        cuda_library="$HOME/.cache/cspaps/nvidia-$nvidia_version/usr/lib/$(uname -m)-linux-gnu"
    fi
fi
if [[ -n $cuda_library && -r $cuda_library/libcuda.so.1 ]]; then
    export LD_LIBRARY_PATH="$cuda_library${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
exec "${python_bin:-python3}" -m cspaps.hami_v5 "$@"
