#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${WORK:?source scripts/env.sh first}"
nvcc="${CUDA_HOME:-/usr/local/cuda}/bin/nvcc"
mkdir -p "$WORK/build"
"$nvcc" -std=c++17 -O3 -lineinfo -arch=sm_89 -rdc=true -Xcompiler -fPIC --cudart shared -shared native/graph.cu -o "$WORK/build/libgraph.so" -lcudadevrt
