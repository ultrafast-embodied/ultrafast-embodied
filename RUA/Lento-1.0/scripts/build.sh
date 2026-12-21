#!/usr/bin/env bash
# Build every library used by the integrated service. No GPU context is created.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
if [[ ! -f .vla/config.sh ]]; then bash scripts/setup.sh; fi
exec 9>.vla/setup.lock
flock -n 9 || { echo "Checkout is busy" >&2; exit 2; }
source scripts/env.sh
exec python -B scripts/compile_kernels.py "$@"
