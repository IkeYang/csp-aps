#!/usr/bin/env bash
# Install the two ABI-incompatible environments into independent local directories.
set -euo pipefail
cd "$(dirname "$0")/.."
py="${HAMI_INSTALL_PYTHON:-python3.11}"
vendor="$PWD/vendor"
render=0
gpu=0
for flag in "$@"; do
  case "$flag" in
    --render) render=1 ;;
    --gpu) gpu=1 ;;
    *) echo "用法  bash scripts/install_hami_v4.sh [--render] [--gpu]" >&2; exit 2 ;;
  esac
done
"$py" - <<'PY'
import platform,sys
if sys.version_info[:2]!=(3,11) or platform.machine() not in ("x86_64","amd64") or sys.platform!="linux":
    raise SystemExit("离线依赖适用于 Linux x86_64 与 CPython 3.11。其他环境请阅读 docs/HAMI-V4.md。")
PY
if [[ ! -s "$vendor/linux-cp311.txt" ]]; then
  echo "请在解压后的 Hami-APS-V4-source 工程目录运行。" >&2; exit 2
fi
addon="${HAMI_RENDER_KIT:-$PWD/../Hami-APS-V4-render}"
if [[ $render == 1 || $gpu == 1 ]]; then
  if [[ ! -s "$addon/blender-cp311.txt" ]]; then
    echo "请将渲染依赖包解压在源码包旁边，或设置 HAMI_RENDER_KIT。" >&2; exit 2
  fi
fi
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INDEX=1 PIP_CONFIG_FILE=/dev/null
install_local_wheels() {
  local where="$1" wheels="$2" requirements="$3"
  if [[ ! -e "$where/bin/python" ]]; then
    "$py" -m venv "$where"
    touch "$where/.hami-v4"
  elif [[ ! -e "$where/.hami-v4" ]]; then
    echo "路径已有其他环境，请将源包解压至空目录再安装。 $where" >&2; exit 2
  fi
  "$where/bin/python" -m pip install --no-index --no-cache-dir --find-links "$wheels" -r "$requirements"
  "$where/bin/python" -m pip check
}
install_local_wheels .aps-v4 "$vendor/wheels" "$vendor/linux-cp311.txt"
if [[ $gpu == 1 ]]; then
  install_local_wheels .aps-v4 "$addon/gpu-wheels" "$addon/gpu-cp311.txt"
fi
if [[ $render == 1 ]]; then
  install_local_wheels .aps-blender "$addon/blender-wheels" "$addon/blender-cp311.txt"
  CUDA_VISIBLE_DEVICES="" .aps-blender/bin/python -c 'import bpy,numpy; print("Blender", bpy.app.version_string, "NumPy",numpy.__version__)'
  for cmd in ffmpeg ffprobe; do
    command -v "$cmd" >/dev/null || echo "系统尚缺 $cmd，影片生成时需要此程序。" >&2
  done
  for f in /usr/share/fonts/truetype/dejavu/DejaVuSansMono{,-Bold}.ttf /usr/share/fonts/opentype/noto/NotoSansCJK-{Regular,Bold}.ttc; do
    [[ -s "$f" ]] || echo "请核对渲染字体位置 $f" >&2
  done
fi
PYTHONPATH="$PWD/src" .aps-v4/bin/python - <<'PY'
from cspaps.hami_v4.spec import case,normalize
from cspaps.hami_v4.plans import static_snapshot
cfg,sc=normalize(case("B"))
s=static_snapshot(cfg)
print("B00",s.signature, "候选镜数",s.n,"AFD", sc.id)
PY
echo "安装检查完成。运行 bash scripts/run_hami_v4.sh gui --port 8765"
