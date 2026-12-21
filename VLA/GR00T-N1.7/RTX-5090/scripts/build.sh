#!/usr/bin/env bash
# Build native kernels for RTX 5090. The build host does not need a GPU.
set -euo pipefail
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo 'Usage: bash RTX-5090/scripts/build.sh [5090_best]'
    exit 0
fi
if [[ $# -gt 1 || ${1:-5090_best} != 5090_best ]]; then
    echo 'Expected 5090_best or no argument' >&2
    exit 2
fi
cd "$(dirname "$0")/.."
NVCC=${NVCC:-${CUDA_HOME:+$CUDA_HOME/bin/}nvcc}
CXX=${CXX:-g++}
PYTHON=${PYTHON:-python}
OUT=src/engine/lib
mkdir -p "$OUT"
common=(-std=c++17 -shared -Xcompiler -fPIC)
sm120a=(-O3 -lineinfo -gencode arch=compute_120a,code=sm_120a "${common[@]}")
precise=("${sm120a[@]}" --fmad=false)
py_include=$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_path("include"))')

# Core
"$NVCC" -arch=sm_120 -rdc=true "${common[@]}" kernels/core/native.cu -o "$OUT/native.so" -lcudadevrt -lcuda
"$NVCC" -O3 -arch=sm_120 --cudart=shared "${common[@]}" kernels/core/request_io.cu -o "$OUT/request_io.so"
"$CXX" -std=c++17 -O3 -shared -fPIC -I"$py_include" kernels/core/request_pack.cpp -o "$OUT/request_pack.so" -L"$OUT" -l:request_io.so -Wl,-rpath,'$ORIGIN'
"$NVCC" "${sm120a[@]}" kernels/core/self_gemm.cu -o "$OUT/self_gemm_native.so"

# Vision
"$NVCC" "${precise[@]}" kernels/vision/qkv_native.cu -o "$OUT/qkv_native.so"
"$NVCC" "${precise[@]}" kernels/vision/kv_attention_native.cu -o "$OUT/kv_attention_native.so"
"$NVCC" "${precise[@]}" kernels/vision/kv_norm_native.cu -o "$OUT/kv_norm_native.so"
"$NVCC" "${precise[@]}" kernels/vision/kv_o_native.cu -o "$OUT/kv_o_native.so"
"$NVCC" "${precise[@]}" kernels/vision/kv_ffn.cu -o "$OUT/kv_ffn.so"
"$NVCC" "${precise[@]}" kernels/vision/merger_tma.cu -lcuda -o "$OUT/merger_tma.so"

# Language
"$NVCC" "${precise[@]}" kernels/language/kt_stream_native.cu -lcuda -o "$OUT/kt_stream_native.so"

# Conditioning
"$NVCC" "${precise[@]}" -DBM=32 -DSTAGES=3 kernels/conditioning/cross_fused_native.cu -o "$OUT/cross_fused_native.so"
"$NVCC" "${sm120a[@]}" kernels/conditioning/vl_boundary_native.cu -o "$OUT/vl_boundary_native.so"
"$NVCC" "${precise[@]}" -DBM=32 kernels/conditioning/vl_attention_native.cu -o "$OUT/vl_attention_native.so"
"$NVCC" "${sm120a[@]}" kernels/conditioning/vl_norm.cu -o "$OUT/vl_norm_native.so"
"$NVCC" "${precise[@]}" kernels/conditioning/vl_qkv_tma.cu -lcuda -o "$OUT/vl_qkv_tma.so"
"$NVCC" "${precise[@]}" kernels/conditioning/vl_down_tma.cu -lcuda -o "$OUT/vl_down_tma.so"

# DiT
"$NVCC" "${precise[@]}" kernels/dit/attention_pdl.cu -o "$OUT/attention_pdl.so"
"$NVCC" "${precise[@]}" -DGROUP=2 -DSTAGES=9 -DPRELOAD=9 -DDS=6 -DDP=4 -DPERSIST=0 -DSWIZZLED=1 -DLINEAR_QUANT=1 -DUSE_PDL=1 kernels/dit/ffn_tma.cu -lcuda -o "$OUT/ffn_tma.so"
