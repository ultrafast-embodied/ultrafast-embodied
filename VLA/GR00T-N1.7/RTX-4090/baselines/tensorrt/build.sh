#!/usr/bin/env bash
# Build the native plans, then the graph-compatible, indexed LLM plan.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out="$NATIVE_ROOT/tensorrt"
mkdir -p "$out/deploy"
if [[ ! -f "$out/.exported" ]]; then
    "$PYTHON" -B "$here/export.py" export
    touch "$out/.exported"
fi
if [[ ! -f "$out/.pipeline" ]]; then
    "$PYTHON" -B "$here/export.py" build
    touch "$out/.pipeline"
fi
"$PYTHON" -B "$here/prepare_llm.py" prepare
"$PYTHON" -B "$here/prepare_llm.py" build
