#!/usr/bin/env bash
# Primeva — local installation (Linux, macOS, Windows via WSL2).
#
#   ./install.sh                 C++ core + tests + Python gym (CPU) + world bake
#   ./install.sh --with-mjx      also an isolated JAX/MJX/Brax env (GPU if NVIDIA present)
#   ./install.sh --no-bake       skip the 36 s continent bake
#
# Requirements: CMake >= 3.20, a C++20 compiler (GCC 11+/Clang 14+), Python 3.10-3.13.
# Optional: Blender 4.x (renders), ffmpeg (video), NVIDIA GPU + driver (MJX/Brax).
set -euo pipefail
cd "$(dirname "$0")"
WITH_MJX=0; BAKE=1
for a in "$@"; do
  case "$a" in
    --with-mjx) WITH_MJX=1 ;;
    --no-bake) BAKE=0 ;;
    *) echo "unknown option $a"; exit 2 ;;
  esac
done
say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
JOBS=$( (command -v nproc >/dev/null && nproc) || sysctl -n hw.ncpu 2>/dev/null || echo 4)
GPU=0; command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1 && GPU=1
PY=$(command -v python3 || command -v python)

say "1/5 C++ core (Release, -ffp-contract=off for bit-exact determinism)"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j "$JOBS"

say "2/5 tests"
./build/primeva_tests

say "3/5 Python gym env (.venv): PyTorch, MuJoCo 3.2.7, tools"
"$PY" -m venv .venv
./.venv/bin/pip install -q --upgrade pip
if [ "$GPU" = 1 ]; then
  ./.venv/bin/pip install -q torch            # CUDA wheels on Linux
else
  ./.venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu || ./.venv/bin/pip install -q torch
fi
./.venv/bin/pip install -q "mujoco==3.2.7" numpy pillow yt-dlp
./.venv/bin/python -c "import torch, mujoco; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'mujoco', mujoco.__version__)"
./.venv/bin/python tools/gym/bodyplan.py tools/gym/bodyplans/pallidrake.json | head -1
./.venv/bin/python tools/validate_creatures.py >/dev/null && echo "creature roster valid"

if [ "$WITH_MJX" = 1 ]; then
  say "3b MJX/Brax env (.venv-mjx) — verified combination"
  "$PY" -m venv .venv-mjx
  ./.venv-mjx/bin/pip install -q --upgrade pip
  if [ "$GPU" = 1 ]; then JAX='jax[cuda12]==0.8.2'; else JAX='jax==0.8.2'; fi
  ./.venv-mjx/bin/pip install -q "brax==0.14.2" "mujoco-mjx==4.0.1" "mujoco==4.0.1" "$JAX"
  ./.venv-mjx/bin/python -c "import jax, brax; print('jax', jax.__version__, jax.devices(), 'brax', brax.__version__)"
fi

if [ "$BAKE" = 1 ]; then
  say "4/5 continent bake (4096^2, ~36 s on 4 cores) + maps"
  mkdir -p out
  ./build/primeva_cli bake --res 4096 --out out/macro.pvm
  ./build/primeva_cli map --macro out/macro.pvm --layer relief --px 1024 --out out/map_relief.png
  for s in "712320 743040 badlands" "343680 650880 site_343680" "351360 662400 site_351360" "505344 778752 site_505344"; do
    set -- $s; mkdir -p out/gym
    ./build/primeva_cli heightmap --macro out/macro.pvm --x "$1" --z "$2" --size 64 --res 0.25 --out "out/gym/$3"
  done
fi

say "5/5 quick checks"
./build/brain_lab explain --days 1 | head -12
echo
echo "Installed. Next: read HANDOFF_SESSIONE_LOCALE.md (it is the prompt for the local Claude Code session)."
[ "$GPU" = 1 ] && echo "NVIDIA GPU detected: you can train with MJX locally (--with-mjx) or use tools/colab/primeva_t4.ipynb on Colab."
command -v blender >/dev/null || echo "Blender not found in PATH (optional, for renders: tools/blender/*.py)."
