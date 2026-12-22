#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py="${HAMI_INSTALL_PYTHON:-python3.11}"
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INDEX=1 PIP_CONFIG_FILE=/dev/null
vendor="$PWD/vendor"
if [[ ! -s "$vendor/linux-cp311.txt" || ! -d "$vendor/wheels" || ! -d "$vendor/blender-wheels" ]]; then
  echo "请从完整哈密 V5 工程包根目录运行。" >&2; exit 2
fi
"$py" - <<'PY'
import platform,sys
if sys.version_info[:2]!=(3,11) or platform.machine() not in ("x86_64","amd64") or sys.platform!="linux":
    raise SystemExit("离线轮包适用于 Linux x86_64 与 CPython 3.11。")
PY
install_wheels() {
  local target="$1" marker="$2" wheel_dir="$3" requirements="$4"
  if [[ ! -e "$target/bin/python" ]]; then
    "$py" -m venv "$target"
    touch "$target/$marker"
  elif [[ ! -e "$target/$marker" ]]; then
    echo "环境目录已存在且不属于 V5，请备份后改用空目录。 $target" >&2; exit 2
  fi
  "$target/bin/python" -m pip install --no-index --no-cache-dir --find-links "$wheel_dir" -r "$requirements"
  "$target/bin/python" -m pip check
}
install_wheels .aps-v5 .hami-v5 "$vendor/wheels" "$vendor/linux-cp311.txt"
install_wheels .aps-blender .hami-v5-render "$vendor/blender-wheels" "$vendor/blender-cp311.txt"
if [[ -d vendor/gpu-wheels ]]; then
  install_wheels .aps-v5 .hami-v5 "$vendor/gpu-wheels" "$vendor/gpu-cp311.txt"
fi
CUDA_VISIBLE_DEVICES="" .aps-blender/bin/python -c 'import bpy,numpy; print("Blender Python",bpy.app.version_string,"NumPy",numpy.__version__)'
for cmd in ffmpeg ffprobe; do command -v "$cmd" >/dev/null || { echo "系统缺少 $cmd。" >&2; exit 2; }; done
PYTHONPATH="$PWD/src" .aps-v5/bin/python - <<'PY'
from cspaps.hami_v5 import catalog
print("V5 案例", len(catalog.lessons()), " · 完整逐镜光学归档", sum(bool(x.get("run")) for x in catalog.lessons().values()))
PY
mkdir -p results/hami_v5/runtime/render-jobs
if [[ -d results/hami_v5/prebuilt/render-jobs ]]; then
  for source in results/hami_v5/prebuilt/render-jobs/V5F-*; do
    [[ -d "$source" ]] || continue
    target="results/hami_v5/runtime/render-jobs/${source##*/}"
    if [[ ! -e "$target/status.json" ]]; then cp -a "$source" "$target"; fi
  done
fi
if [[ -e delivery-manifest.json ]] && .aps-v5/bin/python -c 'import json,sys; sys.exit(json.load(open("delivery-manifest.json")).get("dataset")!="synthetic")'; then
  echo "合成示例已安装。执行 bash scripts/run_hami_v5.sh --synthetic --port 8776 --state results/demo --start 10:45:00"
else
  echo "安装完成。执行 bash scripts/run_hami_v5.sh --port 8766 --state results/hami_v5/runtime"
fi
