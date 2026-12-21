#!/usr/bin/env bash
# One native RPent attempt via the upstream RUAInfer E2E launcher.
set -eo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
cd "$repo"
out=${1:?usage: bash benchmarks/official/evaluate.sh OUTPUT_DIR}
mkdir -p "$out"
out=$(realpath "$out")
source "$repo/scripts/env.sh"
vla_client_env
upstream="$repo/runtime"
client="$upstream/RPent"
if [[ ${LENTO_INTEGRATED:-0} == 1 ]]; then
    export EXPECT_STACK=lento-integrated
else
    export EXPECT_STACK=lento
fi
sha256sum --quiet -c "$repo/benchmarks/official/launcher.sha256"
cd "$out"
mkdir evaluation
cd evaluation
url=http://127.0.0.1:8080
launcher="$upstream/RUAInfer/benchmarks/e2e/run_e2e_suite.py"
python - "$client" "$upstream/RUAInfer" <<'PY' > sources.txt
from pathlib import Path
import sys, rpent.cli.main, ruainfer
for mod,folder in [(rpent.cli.main,sys.argv[1]),(ruainfer,sys.argv[2])]:
    src=Path(mod.__file__).resolve()
    print(src)
    assert src.is_relative_to(Path(folder).resolve())
PY
sha256sum "$launcher" "$client/rpent/cli/main.py" >>sources.txt
if [[ ${LENTO_INTEGRATED:-0} == 1 ]]; then
    sha256sum "$client"/rpent/stateless/{loop,async_observer,ultrafast_bridge}.py \
      "$client"/robots/libero/lento/{surface,observation}.py >>sources.txt
fi
# The model, grounder and segmenter start sequentially on a fresh cache.
deadline=$((SECONDS + 1800))
while true; do
    if curl --noproxy '*' -fsS --max-time 3 "$url/v1/ruainfer/manifest" >manifest.json 2>/dev/null &&
       curl --noproxy '*' -fsS --max-time 3 http://127.0.0.1:26793/health >/dev/null 2>&1 &&
       curl --noproxy '*' -fsS --max-time 3 http://127.0.0.1:28320/health >/dev/null 2>&1 &&
       curl --noproxy '*' -fsS --max-time 3 http://127.0.0.1:29324/health >/dev/null 2>&1; then
        break
    fi
    if [[ -f ../server.pid ]] && ! kill -0 "$(cat ../server.pid)" 2>/dev/null; then
        echo "Model server stopped before readiness" >&2; exit 1
    fi
    if (( SECONDS >= deadline )); then
        echo "Stack startup exceeded 30 minutes. Check server.log and services/." >&2
        exit 1
    fi
    sleep 3
done
python -c 'import os,json
name = json.load(open("manifest.json"))["stack"]
if name != os.getenv("EXPECT_STACK",name):
    raise RuntimeError(f"Unexpected manifest {name}")'
python -m rpent.cli.main check-inference --ruainfer-url "$url" --roles planner observer grounder segmenter 2>&1 | tee health.log
cp "$repo/benchmarks/official/settings.json" model-settings.json
args=(python -m rpent.cli.main --robot libero --libero-type standard --suite libero_10
    --task "${TASK:-0}" --seed "${SEED:-0}" --planner stateless --stateless-backend api
    --max-cells 60 --max-input-tokens 30000 --max-tokens 1024 --stateless-tool-choice auto
    --model-settings "@$repo/benchmarks/official/settings.json" --observer-planning-poll-interval-s 0
    --policy-mode code --code-api lento --no-am --ruainfer-url '{ruainfer_url}'
    --async-observer --pointing-mode molmo --map --output-dir "$PWD/result")
cmd=$(python -c 'import shlex,sys; print(shlex.join(sys.argv[1:]))' "${args[@]}")
call=(python "$launcher" --ruainfer-url "$url" --runner-cmd "$cmd" --output-dir "$PWD")
printf '%q ' "${call[@]}" > command.sh
printf '\n' >>command.sh
"${call[@]}" --dry-run > dry_run.json
if [[ ${LENTO_OBSERVER_PROTOCOL:-legacy} == step-v1 ]]; then
    export PYTHONHASHSEED=0
    sha256sum "$client"/rpent/stateless/{async_observer,observer_prompts}.py \
        "$repo"/benchmarks/official/profiling/{sitecustomize,paired_inputs,boundaries}.py > observer.sha256
fi
if [[ ${PROFILE:-0} == 1 ]]; then
    profile_dir="$repo/benchmarks/official/profiling"
    export LENTO_TRACE_DIR="$PWD" LENTO_TRACE_ROOT="$client/"
    export PYTHONPATH="$profile_dir:$PYTHONPATH"
fi
sampler=
if [[ $EXPECT_STACK == lento && ${PROFILE:-0} == 1 ]]; then
    curl --noproxy '*' --max-time 10 -fsS http://127.0.0.1:26793/metrics >metrics.begin
    python -u -B "$profile_dir/counters.py" >counters.jsonl &
    sampler=$!
    stop_sampler() {
        kill "$sampler" 2>/dev/null || true
        wait "$sampler" 2>/dev/null || true
    }
    trap stop_sampler EXIT
    for _ in {1..100}; do
        if [[ -s counters.jsonl ]]; then break; fi
        sleep 0.1
    done
    [[ -s counters.jsonl ]] || { echo "vLLM counters unavailable" >&2; exit 1; }
fi
rc=0
"${call[@]}" 2>&1 | tee client.log || rc=$?
if (( rc )); then exit "$rc"; fi
if [[ -n ${sampler:-} ]]; then
    sleep 1
    stop_sampler
    trap - EXIT
    curl --noproxy '*' --max-time 10 -fsS http://127.0.0.1:26793/metrics >metrics.end
fi
test -s events.jsonl
python "$repo/benchmarks/official/check.py" "$PWD"
