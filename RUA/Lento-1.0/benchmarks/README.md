# LIBERO-10 benchmarks

## 1. Run an episode

Run from the repository root on eight idle A800 GPUs after [setup](../../../docs/environment.md#2-rua). Use `TASK=0` through `9` and `SEED=0` through `4` for the standard starts.

```bash
bash RUA/Lento-1.0/scripts/run.sh --check
TASK=0 SEED=0 bash RUA/Lento-1.0/scripts/run.sh --compare
```

`--check` verifies the build and [interfaces](../../../docs/correctness.md#1-before-inference) without inference. The [paired check](../../../docs/benchmark.md#2-rua) launches fresh services for vLLM and then RUA. Use `--vllm` for the baseline alone or omit `--compare` for RUA alone. Add `--wait` to wait for busy GPUs. A failed episode is never retried automatically.

The default `step-v1` Observer checks both cameras and finger positions at steps 4, 7, 10, … and waits for each verdict. Two alarms in the last three checks interrupt the motion. Post-action checks stay active. Add `--legacy` for asynchronous sampling.

## 2. Timing

The [project results](../README.md#1-performance) use an asynchronous Observer, BF16 and TP8. Both systems ran five matching starts on each of ten tasks. Each interval runs from the previous motion's last `step` return to the next motion's first `step` call, including camera capture. Different trajectories produce different interval counts.

| Metric | Lento Official (vLLM) | Ultrafast (RUA) | Speedup |
|---|---:|---:|---:|
| Mean action gap | 1,594.5 ms | 778.1 ms | **2.05×** |

[Per-task and pooled means](results/a800/action_gaps.csv) come from the project page. The overall mean weights each gap equally, with 2,202 intervals for vLLM and 1,985 for RUA. Speedup divides the unrounded means.

The local `--compare` command checks the [first five replans](official/profiling/analyze.py) of a single task. Use `first5.raw.mean` for the gap including capture, `first5.replan.mean` for the gap excluding capture and `elapsed_s` for the entire episode. Keep these measurements separate from the pooled results above.

## 3. Inspect a run

Each run writes to its own directory under `runs/`. The graph, kernel order and request logs below apply to RUA. vLLM records engine counters in `evaluation/counters.jsonl`.

| Output | What to check |
| --- | --- |
| `evaluation/result/result.json` | Simulator outcome and termination reason |
| `evaluation/checked.json` | Success, validity, planner errors, execution certainty and token counts |
| `evaluation/observer_check.json` | Scheduled and verified mid-motion checks in `step-v1` |
| `evaluation/result/stateless/async_observer.jsonl` | All individual verdicts and interrupts |
| `evaluation/profile/` | Summary, gaps, planner requests and motion timings |
| `build.json`, `planner_config.json`, `width8.json` | Compiled libraries and captured graphs |
| `planner_order.json`, `observer_order.json` | x07 kernel order on each GPU |
| `requests.jsonl`, `server.log`, `shutdown.json` | Requests, warmup and shutdown |

[The verifier](verify.py) checks task and environment success, planner execution, token accounting, x07 on all eight GPUs and A800 prefill requests. Task 0 with seed 0 requires a complete `first5` sample. Other tasks retain their outcome even when the timing sample is incomplete.
