#!/usr/bin/env bash
# For a new machine only. All compilation runs within the host FIFO.
set -euo pipefail
source "$(dirname "$0")/env.sh"
if [[ -z "${GPU_PROFILE_QUEUE_JOB:-}" ]]; then
    exec "$ROOT/scripts/job.sh" bash "$0" "$@"
fi
if [[ -e "$WORK/venv" ]]; then echo "$WORK/venv already exists" >&2;exit 2;fi
unset GROOT_PACKAGES PYTHONPATH
export PIP_NO_CACHE_DIR=1
"${PY312:-python3.12}" -I -m venv "$WORK/venv"
py=$WORK/venv/bin/python
"$py" -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.9.0+cu128 torchvision==0.24.0+cu128
"$py" -m pip install wheel -r "$SRC/requirements.txt"
MAX_JOBS=${MAX_JOBS:-4} "$py" -m pip install --no-build-isolation flash-attn==2.8.3
if [[ "${1:-}" == "--sim" ]];then
    # Keep the simulator's dependency on GUI OpenCV away from the model.
    "$py" -m pip install --target "$WORK/sim-deps" -c "$SRC/requirements.txt" -r "$SRC/sim-requirements.txt"
fi
