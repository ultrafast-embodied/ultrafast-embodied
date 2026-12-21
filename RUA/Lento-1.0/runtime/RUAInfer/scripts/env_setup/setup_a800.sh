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
# Reproducible uv environment setup for 8xA800 (SM80) with vLLM 0.28.0 + CUDA 13 compat.
set -euo pipefail

VENV_DIR="${1:-${RUAINFER_VENV:-.venv-a800}}"
PYTHON_BASE="${PYTHON_BASE:-python3.12}"
UV_BIN="${UV_BIN:-$(command -v uv)}"
INDEX_URL="${INDEX_URL:-https://pypi.org/simple}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"

mkdir -p "$(dirname "$VENV_DIR")"
"$UV_BIN" venv --python "$PYTHON_BASE" --allow-existing "$VENV_DIR"

"$UV_BIN" pip install --python "$VENV_DIR/bin/python" \
    --default-index "$INDEX_URL" \
    "vllm==0.28.0" \
    "transformers>=4.51.0" \
    "xxhash>=3.5.0" \
    "msgspec>=0.20.0" \
    "urllib3>=2.0.0" \
    "Pillow>=10.0.0" \
    "msgpack>=1.0" \
    "ultralytics>=8.4.0" \
    "ultralytics-thop>=2.0.0" \
    "scipy>=1.14.0" \
    "imageio>=2.35.0" \
    "pyyaml>=6.0" \
    "pydantic>=2.0" \
    "httpx>=0.27" \
    "pytest>=8.0"

"$UV_BIN" pip install --python "$VENV_DIR/bin/python" -e "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)" --no-deps

if [[ -d "${CUDA_HOME}/compat" ]]; then
    export LD_LIBRARY_PATH="${CUDA_HOME}/compat:${CUDA_HOME}/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
"$VENV_DIR/bin/python" -c "import torch, vllm, ruainfer; print('vllm:', vllm.__version__, 'torch:', torch.__version__, 'cuda:', torch.cuda.is_available())"
