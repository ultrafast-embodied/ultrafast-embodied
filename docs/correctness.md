# Correctness checks

## 1. Before inference

From the repository root, run the check for your project. Require exit code 0.

**VLA** checks 20 frames, two calibration archives and the 5090 configuration on CPU. No model download or compilation occurs.

```bash
python3 VLA/GR00T-N1.7/scripts/quickstart.py --check
```

**RUA** requires [local models and scenes](models.md#2-rua). It checks 35 libraries, launcher hashes, initial states, frame handoff, the bundled RLinf LIBERO environment and runtime imports. The [CUDA check](../RUA/Lento-1.0/scripts/check_cuda.py) links against the driver and CUDA runtime, then builds and loads FlashInfer’s `topk.so` for SM80 in a new temporary directory. The check leaves the service cache untouched.

```bash
bash RUA/Lento-1.0/scripts/run.sh --check
```

Require exit code 0 and all four messages. No model server or episode starts.

```text
CUDA link check passed (-lcudart -lcuda)
FlashInfer TopK (SM80) built and loaded from a clean cache
LIBERO client and simulator imports checked
Integrated runtime imports checked, no GPU inference
```

## 2. VLA

On a single allocated GPU, run the numerical check alone or the [full benchmark](quickstart.md#1-vla), which includes it.

```bash
python3 VLA/GR00T-N1.7/scripts/quickstart.py --verify-only
```

For `--verify-only`, require exit code 0, `PASS:` and `"passed": true` in the **new** `summary.json`. Confirm `mode` is `verify` or `benchmark` as requested. `PREPARED:` only confirms setup.

| GPU | Evidence | Details |
|---|---|---|
| 4090 | `frames_passed = 20` and `pooled = true` | Inspect `measurements.json` for per-frame errors against the [limits](../VLA/GR00T-N1.7/RTX-4090/tests/limits.json). |
| 5090 | `frames_passed=20` and all tasks pass | The [paired check](../VLA/GR00T-N1.7/RTX-5090/tests/e2e.py) checks replay, finite decoded actions, relative L2 ≤ 0.05, maximum absolute error ≤ 0.10 and RMSE ≤ 0.025. See `measurements-{task}.json`. |

The [5090 action report](../VLA/GR00T-N1.7/docs/results/5090/action-checks.json) passed **15/20 frames** and failed the overall check. The [447/500 simulator successes](../VLA/GR00T-N1.7/docs/results/5090/libero10.json) measure a separate outcome. For `--baselines all` on 5090, verification covers `5090_best` against BF16 Eager only. A failed check leaves the reports in place and the suite exits nonzero. `--smoke` checks just two frames.

On 4090 the fixed validation seed is 20261212. The [timing run](benchmark.md#1-vla) uses seeds 80504–80523. Check `timing_actions.within_limits` separately. A `WARNING` lists outliers in `timing_actions.failures` even when fixed validation passes.

The [published run](../VLA/GR00T-N1.7/docs/results/4090/summary.json) passed 20/20 fixed frames. With timing seeds, 20/20 met the action limits against eager and 19/20 against the original CUDA Graph (seed 80523 exceeded the limits). On [80 additional observations](../VLA/GR00T-N1.7/docs/results/4090/additional-checks.json), all decoded actions passed. Vision-language features exceeded 4% relative error on 23 frames.

These checks measure numerical agreement. LIBERO-10 success requires [separate simulator trials](benchmark.md#3-closed-loop-success).

For [4090 baselines](benchmark.md#4-external-baselines), run `python3 VLA/GR00T-N1.7/scripts/quickstart.py --gpu 4090 --baselines all --verify-only`. Each runtime is compared with fresh BF16 GR00T actions at the timing seeds. Require 20 frames and an empty `action_failures` per runtime for numerical agreement. Any outlier makes verification exit nonzero. Timing and LIBERO runs record the same deviations without stopping. The [previous replay](../VLA/GR00T-N1.7/docs/results/4090/baseline-replay.json) had 3/20 frames above 5% relative error for each of FlashRT and APXINF.

## 3. RUA

After [one episode](quickstart.md#2-rua), check the printed run directory.

- Require `exit.status` to contain `0`. For RUA, the [verifier](../RUA/Lento-1.0/benchmarks/verify.py) checks the episode, all eight GPU ranks and request accounting.
- In `evaluation/checked.json`, require `success`, `environment_success`, `valid` and `eligible_for_aggregation`. The stack must be `lento` for vLLM and `lento-integrated` for RUA.
- For `step-v1`, require `evaluation/observer_check.json` with `scheduled == verified > 0`. The [checker](../RUA/Lento-1.0/benchmarks/official/verify_observer.py) matches control steps, dual-camera requests and verdicts. Missing, stale or failed checks and confirmed mid-motion alarms invalidate the run.
- For `--compare`, require five complete replanning gaps and matched planner requests per backend. The [runner](../RUA/Lento-1.0/scripts/compare.py) also checks the commit, build, preset, task, seed, launcher and Observer protocol.
- With `--repeat N`, require N passing pairs and a complete `series-*/summary.json`. The first failure stops the series.
- On failure, inspect `server.log`, `evaluation/client.log` and the [simulator outcome](../RUA/Lento-1.0/benchmarks/README.md#3-inspect-a-run).
