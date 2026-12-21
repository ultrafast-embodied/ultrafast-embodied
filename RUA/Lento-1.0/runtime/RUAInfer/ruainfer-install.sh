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

set -euo pipefail

# Bootstrap a RUAInfer virtual environment using uv while keeping the core
# editable install lightweight (zero GPU packages unless extras are selected).
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required to bootstrap RUAInfer:" >&2
  echo "https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
fi

venv_dir="${RUAINFER_VENV:-$repo_root/.venv}"
extras=""
python_ver="${RUAINFER_PYTHON:-3.11}"
editable=1

while (($# > 0)); do
  case "$1" in
    --venv)
      venv_dir="$2"
      shift 2
      ;;
    --extras)
      extras="$2"
      shift 2
      ;;
    --python)
      python_ver="$2"
      shift 2
      ;;
    --no-editable)
      editable=0
      shift
      ;;
    -h|--help)
      cat <<USAGE
Usage: ./ruainfer-install.sh [--venv PATH] [--extras vllm,dev] [--python 3.11] [--no-editable]
USAGE
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

uv venv --python "$python_ver" "$venv_dir"
target="$repo_root"
if [[ -n "$extras" ]]; then
  target="$repo_root[$extras]"
fi

if ((editable)); then
  uv pip install --python "$venv_dir/bin/python" -e "$target"
else
  uv pip install --python "$venv_dir/bin/python" "$target"
fi

echo "RUAInfer installed into $venv_dir"
