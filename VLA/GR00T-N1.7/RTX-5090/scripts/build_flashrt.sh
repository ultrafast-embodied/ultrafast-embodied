#!/usr/bin/env bash
# Run with the Quickstart Python environment active. No FlashRT pip install.
set -euo pipefail
: "${1:?Usage: bash scripts/build_flashrt.sh /path/to/FlashRT}"
src=$(cd "$1" && pwd)
rev=f0653da8ed18505d2bd2177c78f9eac6cb6626ee
if [[ $(git -C "$src" rev-parse HEAD) != "$rev" ]]; then
    echo "Expected FlashRT $rev. Pass a checkout of that revision." >&2
    exit 1
fi
python_bin=$(command -v python)
"$python_bin" -m pybind11 --cmakedir >/dev/null
cutlass=${CUTLASS_DIR:-"$src/third_party/cutlass"}
if [[ ! -f "$cutlass/include/cutlass/cutlass.h" ]]; then
    echo "Set CUTLASS_DIR or clone NVIDIA/cutlass v4.4.2 into $cutlass." >&2
    exit 1
fi
cmake -S "$src" -B "$src/build-5090" -DGPU_ARCH=120 \
    -DCUTLASS_DIR="$(cd "$cutlass" && pwd)" -DPython3_EXECUTABLE="$python_bin" \
    -DCMAKE_BUILD_TYPE=Release
cmake --build "$src/build-5090" --parallel "${MAX_JOBS:-2}" --target flash_rt_kernels flash_rt_fa2
"$python_bin" - "$src/flash_rt" <<'PY'
import importlib
from pathlib import Path
import sys

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
for name in ("flash_rt_kernels", "flash_rt_fa2"):
    binary = Path(importlib.import_module(name).__file__).resolve()
    if binary.parent != root:
        raise SystemExit(f"Unexpected {name} extension: {binary}")
    print(binary)
PY
