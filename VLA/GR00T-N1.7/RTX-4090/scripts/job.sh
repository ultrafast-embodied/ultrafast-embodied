#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
GPU_INDEX="${GPU_INDEX:-0}"
if [[ -z "${GPU_PROFILE_QUEUE_JOB:-}" ]]; then
    if [[ ! -f "$QUEUE" ]]; then
        echo "Set QUEUE or LIBERO_QUEUE_CLIENT to the GPU queue script, or add gpu_profile_queue.py to PATH." >&2
        exit 1
    fi
    exec python3 -I -B "$QUEUE" run --queue-dir "$QDIR" --partition host --gpus "$GPU_INDEX" -- bash "$0" "$@"
fi
[[ "$GPU_PROFILE_QUEUE_JOB" == "$QDIR"/jobs/* && -f "$GPU_PROFILE_QUEUE_JOB" && "${GPU_PROFILE_QUEUE_CPU_ONLY:-0}" == 0 ]]
sudo -n /usr/bin/nvidia-smi -i "$GPU_INDEX" -lgc 2520,2520
trap 'sudo -n /usr/bin/nvidia-smi -i "$GPU_INDEX" -rgc' EXIT
echo "queue=$GPU_PROFILE_QUEUE_JOB"
"$@"
