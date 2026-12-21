#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
if [[ -z "${GPU_PROFILE_QUEUE_JOB:-}" && "${GROOT_EXCLUSIVE_GPU:-0}" != 1 ]]; then
  exec "$ROOT/scripts/job.sh" bash "$0" "$@"
fi
mode=${1:-$(cat "$ROOT/scripts/variant")}
tag=$(date +%Y%m%d-%H%M%S)-$mode-$$
stage=$WORK/runs/$tag
mkdir -p "$stage/input/starter" "$stage/trusted/starter"
ln -s "$SRC" "$stage/input/starter/runtime"
if [[ -e "$WORK/trusted/starter/runtime" ]]; then
  trusted=$WORK/trusted
else
  trusted=$stage/trusted
  ln -s "$SRC" "$stage/trusted/starter/runtime"
fi
(cd "$SRC/tests/ultrafast" && sha256sum -c SHA256SUMS)
python3 -I -B "$trusted/starter/runtime/tests/ultrafast/evaluate.py" "$stage/input" "$stage/evaluation" --prepare-only --trusted "$trusted"
rt="$stage/evaluation/starter/runtime"
bash "$rt/run_all.sh" "$mode" "$stage/report.json"
if [[ -n "${SAVE_CHECKPOINT:-}" && "${GROOT_VERIFY_ONLY:-0}" != 1 ]]; then
  python3 -I -B "$ROOT/scripts/save.py" "$stage" "$ROOT" "$WORK"
fi
echo "report=$stage/report.json"
