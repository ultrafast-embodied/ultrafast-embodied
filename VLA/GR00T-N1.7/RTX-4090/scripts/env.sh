#!/usr/bin/env bash
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SRC="${SRC:-$ROOT/source code}"
WORK=${WORK:-$(dirname "$ROOT")/process}
ASSETS=${ASSETS:-"$WORK/assets"}
export ASSETS CHECKPOINT=${CHECKPOINT:-$ASSETS/libero_10} COSMOS=${COSMOS:-$WORK/cosmos} ISAAC=${ISAAC:-$WORK/isaac}
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 NO_ALBUMENTATIONS_UPDATE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
export TMPDIR=$WORK/tmp XDG_CACHE_HOME=$WORK/cache CUDA_CACHE_PATH=$WORK/cache/cuda TRITON_CACHE_DIR=$WORK/cache/triton HF_HOME=$WORK/cache/hf TORCH_EXTENSIONS_DIR=$WORK/cache/ext
export WORK SRC ROOT CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
mkdir -p "$TMPDIR" "$WORK"/{cache,runs,build}
export QUEUE=${QUEUE:-${LIBERO_QUEUE_CLIENT:-$(command -v gpu_profile_queue.py || true)}}
export QDIR=${QDIR:-${LIBERO_QUEUE_DIR:-/tmp/$(hostname -s)-gpu-profile-queue}}
if [[ -z "${GROOT_PY:-}" ]]; then
    if [[ -x "$WORK/venv/bin/python" ]]; then
        GROOT_PY="$WORK/venv/bin/python"
    else
        GROOT_PY=$(command -v python3.12 || command -v python3)
    fi
fi
export GROOT_PY
export PYTHONPATH="$SRC:$ISAAC${GROOT_PACKAGES:+:$GROOT_PACKAGES}"
if [[ -d "$WORK/sim-deps" ]]; then export LIBERO_EXTRA=${LIBERO_EXTRA:-$WORK/sim-deps}; fi
