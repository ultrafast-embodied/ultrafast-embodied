#!/usr/bin/env bash
# Submit one simulation task at a time. Each gets a new FIFO ticket.
set -euo pipefail
source "$(dirname "$0")/env.sh"
mode=${VARIANT:-$(cat "$ROOT/scripts/variant")}
dst=${SIM_OUT:-$WORK/runs/libero10-$(date +%Y%m%d-%H%M%S)-$mode}
mkdir -p "$dst"
if [[ ! -f "$WORK/build/libgraph.so" ]]; then "$ROOT/scripts/job.sh" bash "$SRC/build.sh"; fi
for task in ${TASKS:-0 1 2 3 4 5 6 7 8 9}; do
  echo "LIBERO-10 task $task at $(date -Is)"
  "$ROOT/scripts/job.sh" "$GROOT_PY" -B ${GROOT_PACKAGES:+-S} -u "$SRC/tests/libero10.py" --variant "$mode" \
     --out "$dst/task-$task.json" --tasks "$task" --first "${FIRST:-0}" --episodes "${EPISODES:-50}" \
     --chunk 8 --max-steps 520 > "$dst/task-$task.log" 2>&1 || { tail -30 "$dst/task-$task.log"; exit 1; }
  tail -2 "$dst/task-$task.log"
done
python3 -I -B "$ROOT/scripts/aggregate.py" "$dst"
