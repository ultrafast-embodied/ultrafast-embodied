#!/usr/bin/env bash
set -euo pipefail
# Build in a private copy because FlashRT places both extensions inside its source tree.
src=$1
cutlass=$2
out=$3
deps=$4
export PATH="$deps/cmake/data/bin:$PATH"
export PYTHONPATH="$deps"
if [[ ! -f "$out/source/CMakeLists.txt" ]]; then
    mkdir -p "$out"
    cp -a "$src" "$out/source"
fi
cmake -S "$out/source" -B "$out/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE="$PYTHON" \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA_HOME" \
  -DCUTLASS_DIR="$cutlass" -DGPU_ARCH=89 -DFLASHRT_SLIM_BUILD=ON \
  -DFA2_ARCH_NATIVE_ONLY=ON -DFA2_HDIMS='64;96;128;256' -DFA2_DTYPES='fp16;bf16' \
  -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF
cmake --build "$out/build" --target flash_rt_kernels flash_rt_fa2 -j "${MAX_JOBS:-4}"
