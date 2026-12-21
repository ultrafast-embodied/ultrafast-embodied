#!/usr/bin/env bash
# Configure a private VLA & RUA environment without activating a shell or changing site files.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
mkdir -p .vla
exec 9>.vla/setup.lock
flock -n 9 || { echo "Another setup, build or run is active in this checkout." >&2; exit 2; }
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=""
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
exec "$(command -v python3 || command -v python3.12)" -B scripts/configure.py "$@"
