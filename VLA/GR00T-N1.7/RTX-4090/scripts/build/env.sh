#!/bin/bash
set -euo pipefail
export SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$SRC:$ISAAC${GROOT_PACKAGES:+:$GROOT_PACKAGES}"
