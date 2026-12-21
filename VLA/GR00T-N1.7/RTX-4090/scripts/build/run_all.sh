#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
(cd tests/ultrafast && sha256sum -c SHA256SUMS)
bash build.sh
"$GROOT_PY" -B ${GROOT_PACKAGES:+-S} -u tests/run_tests.py
"$GROOT_PY" -B ${GROOT_PACKAGES:+-S} -u tests/check_frames.py --variant "$1" --out "$2"
if [[ "${GROOT_VERIFY_ONLY:-0}" != 1 ]]; then
    "$GROOT_PY" -B ${GROOT_PACKAGES:+-S} -u tests/bench.py --out "$2" --rounds "${ROUNDS:-100}"
fi
