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
# Reproducible uv environment setup for 1x NVIDIA B300 (SM103a) with vLLM 0.28.0 + FlashInfer NVFP4.
set -euo pipefail

VENV_DIR="${1:-${RUAINFER_VENV:-.venv-b300}}"
PYTHON_BASE="${PYTHON_BASE:-python3.11}"
UV_BIN="${UV_BIN:-$(command -v uv)}"
INDEX_URL="${INDEX_URL:-https://pypi.org/simple}"
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"

mkdir -p "$(dirname "$VENV_DIR")"
"$UV_BIN" venv --python "$PYTHON_BASE" --allow-existing "$VENV_DIR"

"$UV_BIN" pip install --python "$VENV_DIR/bin/python" \
    --default-index "$INDEX_URL" \
    "vllm==0.28.0" \
    "transformers>=4.51.0" \
    "safetensors>=0.4.5" \
    "xxhash>=3.5.0" \
    "msgspec>=0.20.0" \
    "msgpack>=1.0" \
    "Pillow>=10.0.0" \
    "ultralytics>=8.4.0" \
    "scipy>=1.14.0" \
    "imageio>=2.35.0" \
    "pyyaml>=6.0" \
    "pydantic>=2.0" \
    "httpx>=0.27" \
    "pytest>=8.0"

"$UV_BIN" pip install --python "$VENV_DIR/bin/python" -e "$REPO_ROOT" --no-deps

export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-10.3a}"
"$VENV_DIR/bin/python" -c "import torch, vllm, ruainfer; print('B300 env ready -> vllm:', vllm.__version__, 'torch:', torch.__version__, 'gpus:', torch.cuda.device_count())"
