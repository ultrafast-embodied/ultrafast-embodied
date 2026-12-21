#!/usr/bin/env bash
# Copyright 2026 The RUAInfer Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Reproducible SM90a (H100) CUDA 12.8 source build script for vLLM 0.28.0.
set -euo pipefail

WORK_DIR="${WORK_DIR:-/dev/shm/ruainfer_h100_vllm}"
VENV_DIR="${1:-${VENV_DIR:-$WORK_DIR/envs/vllm028}}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
MAX_JOBS="${MAX_JOBS:-64}"
NVCC_THREADS="${NVCC_THREADS:-2}"
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"

mkdir -p "$WORK_DIR"/{src,wheels,logs}

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    echo "ERROR: Create base Python 3.11 venv with torch+cu12 at $VENV_DIR first." >&2
    exit 1
fi

export PATH="$VENV_DIR/bin:$CUDA_HOME/bin:$PATH"
export CUDA_HOME
export TORCH_CUDA_ARCH_LIST="9.0a"
export VLLM_TARGET_DEVICE="cuda"
export MAX_JOBS
export NVCC_THREADS

SRC_DIR="$WORK_DIR/src/vllm-0.28.0"
if [[ ! -d "$SRC_DIR" ]]; then
    cd "$WORK_DIR/src"
    "$VENV_DIR/bin/pip" download --no-deps --no-binary :all: vllm==0.28.0
    "$VENV_DIR/bin/pip" download --no-deps --only-binary :all: vllm==0.28.0
    tar -xzf vllm-0.28.0.tar.gz
    "$VENV_DIR/bin/python" -c "
import zipfile, pathlib
dst = pathlib.Path('$SRC_DIR')
with zipfile.ZipFile(next(pathlib.Path('$WORK_DIR/src').glob('vllm-0.28.0-*.whl'))) as zf:
    for name in ('vllm/vllm-rs', 'vllm/_rust_tool_parser.abi3.so'):
        if name in zf.namelist():
            out = dst / name
            out.write_bytes(zf.read(name))
            out.chmod(0o755)
"
fi

# CUDA 12.8 CCCL compatibility patch for cooperative_topk.cuh
"$VENV_DIR/bin/python" - "$SRC_DIR/csrc/libtorch_stable/cooperative_topk.cuh" <<'PYEOF'
import pathlib, sys
p = pathlib.Path(sys.argv[1])
if not p.is_file():
    sys.exit(0)
txt = p.read_text()
old = "__device__ __forceinline__ uint32_t load_relaxed(uint32_t* ptr) {"
new = (
    "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900\n"
    "__device__ __forceinline__ uint32_t load_relaxed(uint32_t* ptr) {"
)
if "defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900" not in txt and old in txt:
    txt = txt.replace(old, new, 1)
    p.write_text(txt)
PYEOF

cd "$SRC_DIR"
"$VENV_DIR/bin/pip" install --no-build-isolation --no-deps -e .
"$VENV_DIR/bin/pip" install --no-deps -e "$REPO_ROOT"
echo "H100 SM90a vLLM 0.28.0 + RUAInfer environment ready at $VENV_DIR"
