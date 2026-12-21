# Source from setup checks, build.sh and run.sh. Keep mutable files under this checkout.
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export ROOT
cd "$ROOT"
export VLA_STATE="$ROOT/.vla"
env_file="${VLA_CONFIG_FILE:-$VLA_STATE/config.sh}"
if [[ ! -s "$env_file" ]]; then echo "Run scripts/setup.sh first." >&2; exit 2; fi
source "$env_file"
if [[ "$VLA_CHECKOUT" != "$ROOT" ]]; then echo "Checkout moved. Re-run scripts/setup.sh." >&2; exit 2; fi
unset PYTHONOPTIMIZE PYTHONHOME PYTHONPYCACHEPREFIX VLLM_WORKER_MULTIPROC_METHOD
export VIRTUAL_ENV="$VLA_SERVER" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PATH="$VLA_STATE/bin:$VLA_SERVER/bin:$CUDA_HOME/bin:$PATH"
export NVCC="$CUDA_HOME/bin/nvcc" CUDACXX="$CUDA_HOME/bin/nvcc"
# FlashInfer links with the host C++ compiler. The CUDA wheel only ships libcudart.so.13.
export LIBRARY_PATH="$VLA_STATE/link${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$VLA_STATE/link:$CUDA_HOME/lib:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCH_CUDA_ARCH_LIST=8.0 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HOME="$VLA_STATE/home" TMPDIR="$VLA_STATE/tmp" XDG_CACHE_HOME="$VLA_STATE/cache"
export XDG_CONFIG_HOME="$VLA_STATE/config" XDG_DATA_HOME="$VLA_STATE/data"
export HF_HOME="$XDG_CACHE_HOME/hf" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 YOLO_OFFLINE=True
export TORCH_HOME="$XDG_CACHE_HOME/torch" TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/extensions"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
export FLASHINFER_WORKSPACE_BASE="$XDG_CACHE_HOME/flashinfer" VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" MPLCONFIGDIR="$XDG_CACHE_HOME/mpl" NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
export YOLO_CONFIG_DIR="$XDG_CONFIG_HOME/ultralytics" RUAINFER_STATE_DIR="$VLA_STATE/state"
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1
export MODEL_ROOT="$VLA_STATE/models" LENTO_CONFIG="$VLA_STATE/a800.yaml"
export CUDA_VISIBLE_DEVICES=""
export VLA_SITE="lib/python3.12/site-packages"
export PYTHONPATH="$ROOT/runtime/engine:$VLA_CLIENT/$VLA_SITE:$ROOT/runtime/RPent:$ROOT/runtime/RUAInfer:$ROOT/8x-A800-80GB/kernels"
export LIBERO_CONFIG_PATH="$VLA_STATE/libero" LIBERO_TYPE=standard
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0
export PYNPUT_BACKEND=dummy IMAGEIO_FFMPEG_EXE="$(command -v ffmpeg)"
vla_client_env() {
    export CUDA_VISIBLE_DEVICES=""
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    export PYTHONPATH="$ROOT/runtime/RPent:$ROOT/runtime/RUAInfer:$ROOT/benchmarks/vendor/RLinf:$VLA_STATE/libero:$VLA_SIM_PATH:$VLA_SERVER/$VLA_SITE:$VLA_CLIENT/$VLA_SITE:$ROOT/runtime/engine:$ROOT/8x-A800-80GB/kernels"
    export HOME="$VLA_STATE/client" TMPDIR="$VLA_STATE/client/tmp"
    export XDG_CACHE_HOME="$HOME/cache" XDG_CONFIG_HOME="$HOME/config"
    export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba" MPLCONFIGDIR="$XDG_CACHE_HOME/mpl"
    unset LIBGL_ALWAYS_SOFTWARE GALLIUM_DRIVER LP_NUM_THREADS
}
ulimit -c 0
