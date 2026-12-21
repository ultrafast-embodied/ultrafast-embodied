#!/usr/bin/env bash
set -euo pipefail
src=$1
out=$2
mkdir -p "$out"
export CUDA_PATH="$CUDA_HOME" PYO3_PYTHON="$PYTHON"
export APXINF_CUDA_ARCH=sm_89 APXINF_NVCC_PARALLELISM=3
export CARGO_TARGET_DIR="$out/build" CARGO_BUILD_JOBS="${MAX_JOBS:-4}"
args=(--locked --release -p apxinf-py --features cuda,extension-module)
if [[ ${BASELINES_OFFLINE:-0} == 1 ]]; then args+=(--offline); fi
(cd "$src" && cargo build "${args[@]}")
suffix=$("$PYTHON" -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
cp "$CARGO_TARGET_DIR/release/libapxinf_py.so" "$out/apxinf_py$suffix"
gcc -shared -fPIC -O2 -I"$CUDA_HOME/include" "$(dirname "$0")/scope.c" -ldl -pthread -o "$out/scope.so"
