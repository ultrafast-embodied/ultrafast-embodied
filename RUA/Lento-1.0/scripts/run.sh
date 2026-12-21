#!/usr/bin/env bash
# Each pair uses fresh LIBERO episodes. No retries or persistent services.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
if [[ ${1:-} == --report ]]; then
    (( $# == 1 )) || { echo "Use --report on its own" >&2; exit 2; }
    exec "$(command -v python3 || command -v python3.12)" -I -B scripts/report.py
fi
repeats=()
wait_for_gpu=0
check_only=0
backend=integrated
export LENTO_OBSERVER_PROTOCOL=step-v1
while (( $# )); do
    case "$1" in
        --wait) wait_for_gpu=1 ;;
        --legacy) export LENTO_OBSERVER_PROTOCOL=legacy ;;
        --repeat)
            [[ ${2:-} =~ ^[1-9][0-9]*$ && ${#repeats[@]} == 0 ]] || {
                echo "Supply --repeat once with a positive integer" >&2; exit 2;
            }
            repeats=(--repeat "$2"); shift ;;
        --check) check_only=1 ;;
        --vllm|--compare)
            [[ "$backend" == integrated ]] || { echo "Choose one backend" >&2; exit 2; }
            backend="${1#--}" ;;
        -h|--help) echo "Usage: TASK=0 SEED=0 bash $0 [--wait] [--legacy] [--report|--check|--vllm|--compare [--repeat N]]"
            echo "  --report   Read archived step-v1 checks offline"
            echo "  --check    Build and verify without inference"
            echo "  --compare  Run one vLLM/RUA pair (default without options: RUA only)"
            exit 0 ;;
        *) echo "Unexpected argument: $1" >&2; exit 2 ;;
    esac
    shift
done
export TASK="${TASK:-0}" SEED="${SEED:-0}" PROFILE=1
if ! [[ $TASK =~ ^[0-9]$ && $SEED =~ ^[0-9]+$ ]]; then echo "Invalid TASK or SEED" >&2; exit 2; fi
if (( check_only )) && [[ $backend != integrated || $wait_for_gpu != 0 || $LENTO_OBSERVER_PROTOCOL != step-v1 ]]; then
    echo "Use --check on its own" >&2
    exit 2
fi
if (( ${#repeats[@]} )) && [[ $backend != compare ]]; then
    echo "--repeat requires --compare" >&2; exit 2
fi
if [[ $backend == compare ]]; then
    args=("${repeats[@]}")
    if (( wait_for_gpu )); then args+=(--wait); fi
    exec "$(command -v python3.12 || command -v python3)" -I -B scripts/compare.py "${args[@]}"
fi
[[ -s .vla/config.sh ]] || bash scripts/setup.sh
[[ -s .vla/current/manifest.json ]] || bash scripts/build.sh
exec 9>.vla/setup.lock
flock -n 9 || { echo "Checkout is busy" >&2; exit 2; }
source scripts/env.sh
source benchmarks/official/stack.sh
unset GPUS LENTO_ALIGN_FEEDBACK LENTO_PAIR_INPUTS LENTO_UUID_PAIR LENTO_UPSTREAM LENTO_PAIRED_STOCK LENTO_RESET_REFERENCE LENTO_UUID_CASE SUITE_REQUEST_LOG SUITE_LOG_OFFSET LENTO_RECORD_PREVIEW
unset LENTO_INTEGRATED OBSERVER_X07 LENTO_A800_OPT
if [[ $backend == vllm ]]; then
    export EXPECT_STACK=lento
else
    export LENTO_INTEGRATED=1 EXPECT_STACK=lento-integrated OBSERVER_X07=1 LENTO_A800_OPT=1
fi
build=$(realpath "$VLA_STATE/current")
export LENTO_RUN_CONFIG="$build/x07.json" LENTO_A800_LIB="$build/a800"
export U="$build/ultra" RUN_OUTPUT="$build/cu13"
python -B scripts/compile_kernels.py --check
sha256sum --quiet -c benchmarks/official/launcher.sha256
python -B benchmarks/official/preset.py "$LENTO_CONFIG"
if (( check_only )); then
    # Match the vLLM server's import path, with devices still hidden.
    PYTHONPATH="$ROOT/runtime/RUAInfer" python -B scripts/check_cuda.py --topk
    export RUAINFER_SHM_MEDIA_ROOT="$VLA_STATE/tmp/check-media"
    (vla_client_env
     python -B - <<'PY'
from pathlib import Path
from components.sim.libero.env_server import build_env_cfg
from components.sim.libero.contacts import pad_contact_worker_port
from components.sim.libero.reset_seed import deterministic_libero_class
from rlinf.envs import get_env_cls
from rlinf.envs.sim.libero.libero_env import LiberoEnv
from robots.libero.lento import surface
import rlinf
assert Path(rlinf.__file__).resolve().is_relative_to(Path.cwd() / "benchmarks/vendor/RLinf")
assert get_env_cls("libero") is LiberoEnv
assert build_env_cfg(task_suite_name="libero_10").task_suite_name == "libero_10"
print("LIBERO client and simulator imports checked")
PY
     python -B benchmarks/test_handoff.py client
     python -B benchmarks/official/initial_states.py "$VLA_STATE/initial-states.json")
    WORK="$VLA_STATE/tmp" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -B -m pytest -q -p no:cacheprovider benchmarks/official
    python -B benchmarks/test_handoff.py views
    WORK="$VLA_STATE/tmp" python -B - <<'PY'
import launcher, torch
from prefill.runtime import OptimizedRuntime
from pathlib import Path
import ruainfer
assert Path(ruainfer.__file__).resolve().is_relative_to(Path.cwd()/"runtime/RUAInfer")
assert not torch.cuda.is_initialized()
print("Integrated runtime imports checked, no GPU inference")
PY
    exit 0
fi
gpu_count=$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -c 'A800' || true)
if [[ "$gpu_count" != 8 ]]; then echo "This release requires 8 A800 GPUs." >&2; exit 2; fi
while true; do
    busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
    [[ -n "$busy" ]] || break
    if (( ! wait_for_gpu )); then echo "GPUs busy. Use --wait to wait for all eight devices." >&2; exit 3; fi
    echo "$(date -Is) Waiting for idle GPUs"
    sleep 60
done
check_stack_ports
mkdir -p "$ROOT/runs"
out=$(mktemp -d "$ROOT/runs/$backend-t$TASK-s$SEED-$(date +%Y%m%d-%H%M%S)-XXXXXX")
echo "Run directory $out"
cp "$build/manifest.json" "$out/build.json"
cp "$LENTO_CONFIG" "$out/a800.yaml"
if [[ -e "$ROOT/../../.git" ]]; then
    git -C "$ROOT/../.." rev-parse --verify HEAD >"$out/revision" 2>/dev/null || echo 'exported source' >"$out/revision"
else
    echo 'exported source' >"$out/revision"
fi
shm=$(mktemp -d /dev/shm/vla-rua.XXXXXXXX)
export RUAINFER_SHM_MEDIA_ROOT="$shm/media"
finish_episode() {
    status=$?
    trap - EXIT
    stop_stack || status=4
    if [[ -d "$shm" && "$shm" == /dev/shm/vla-rua.???????? && -O "$shm" && ! -L "$shm" ]]; then
        python -B -c 'import shutil,sys;shutil.rmtree(sys.argv[1])' "$shm"
    fi
    echo "$status" >"$out/exit.status"
    if (( status )); then echo "Check $out/server.log and $out/evaluation/client.log" >&2; fi
    exit "$status"
}
trap finish_episode EXIT
trap 'exit 130' INT TERM
mkdir -m 700 "$RUAINFER_SHM_MEDIA_ROOT"
if [[ $backend == vllm ]]; then
    # Only the service's allowed media directory is per-run. Keep the checked preset for comparison.
    python -B benchmarks/official/preset.py "$LENTO_CONFIG" "$RUAINFER_SHM_MEDIA_ROOT" "$out/server.yaml"
    export LENTO_CONFIG="$out/server.yaml"
fi
start_stack "$out"
bash benchmarks/official/evaluate.sh "$out" 9>&-
stop_stack
python -B benchmarks/official/profiling/analyze.py "$out/evaluation"
if [[ "$LENTO_OBSERVER_PROTOCOL" == step-v1 ]]; then
    python -B benchmarks/official/verify_observer.py "$out/evaluation"
fi
if [[ $backend == vllm ]]; then
    python -B scripts/compare.py --verify-vllm "$out"
else
    python -B benchmarks/verify.py "$out" "$TASK" "$SEED"
fi
