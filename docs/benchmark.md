# Reproducing results

Use the [quick start](quickstart.md) from the repository root. Record the commit, GPU, driver, model and input type. Check [correctness](correctness.md) before reporting timings from the printed run directory.

## 1. VLA

Measure one request from CPU inputs to decoded CPU actions. Setup, graph capture and warmup are excluded. On a reserved GPU, choose one command.

```bash
python3 VLA/GR00T-N1.7/scripts/quickstart.py --gpu 4090 --lock-clocks
```

Use `--lock-clocks` only on an exclusive card with permission to set and reset clocks. It requests 2520 MHz for both phases and resets the lock afterwards. If the scheduler already enforces 2520 MHz, use `--strict-clocks` instead. Omit both options to record clocks without changing them.

```bash
python3 VLA/GR00T-N1.7/scripts/quickstart.py --gpu 5090
```

| Run | Protocol | Optimized end-to-end latency in `summary.json` |
|---|---|---|
| RTX 4090 · `--baselines official` | GR00T Official runs `Gr00tPolicy.get_action` on the same 20 observations, with native GPU noise generation. | `latency["gr00t_official"].p50_ms` |
| RTX 4090 | PyTorch CUDA Graph, then `4090_best`. Same 20 frames and noise, 10 warmups and 100 timed calls per frame per scope, 2,000 samples each. | `latency["4090_best"].p50_ms` |
| RTX 5090 | PyTorch Eager and `5090_best`. Each task alternates two observations for 20 warmups and 200 timed calls per runtime. | `pooled_p50_ms["5090_best"]` |


Read `results.md` next to the new summary. Speedup uses the local reference divided by optimized latency. Raw calls are in `measurements*.json`.

- The separate [GR00T Official run](../VLA/GR00T-N1.7/docs/results/4090/official.json) measured 47.209 ms end to end and 44.900 ms for the model. The 10.200 ms optimized runtime is **4.63×** faster end to end. [Per-frame timings](../VLA/GR00T-N1.7/docs/results/4090/official-measurements.json)
- The [4090 timing run](../VLA/GR00T-N1.7/docs/results/4090/summary.json) measured 30.890 ms for PyTorch CUDA Graph and 10.200 ms for `4090_best` (3.03×). Confirm 2,000 samples each, `clock_in_range=true` and 2520 MHz throughout. The [FlashRT reference](../VLA/GR00T-N1.7/docs/results/4090/baselines.json) is 18.299 ms (1.79×). [Measurement details](../VLA/GR00T-N1.7/RTX-4090/README.md#1-run-and-verify)

**RTX 5090 timing protocols**

| Source | End-to-end latency |
|---|---|
| [README table](../VLA/GR00T-N1.7/docs/results/5090/summary.json) | 149 and 155 tokens. Per length, take the median of three process P50s (30 warmups and 200 calls each), then average both lengths. `5090_best` took **4.7207 ms** and FlashRT took 11.6412 ms. |
| Current Quick Start | Pool 2,000 calls across 10 tasks per runtime and take the median. The default reference is PyTorch Eager. |

The [500 episodes](../VLA/GR00T-N1.7/docs/results/5090/libero10.json) use LIBERO weights and measure closed-loop success separately.

For [five-way timing and block profiles](../VLA/GR00T-N1.7/RTX-5090/README.md#compare-runtimes-and-profile-blocks), run the following from the repository root.

```bash
python3 VLA/GR00T-N1.7/scripts/quickstart.py --gpu 5090 --baselines all
```

Read `benchmark/results.md` for end-to-end and GPU timings, `profile/results.md` for block timings and `verify/summary.json` for action errors. TensorRT shares one dynamic engine set across prompts. The [short comparison](quickstart.md#1-vla) uses task 0 only. Exclude it from full-run figures.

## 2. RUA

**Project page.** The [reported timings](../RUA/Lento-1.0/benchmarks/README.md#2-timing) pool all intervals by backend across 100 LIBERO-10 episodes with an asynchronous Observer. The [CSV](../RUA/Lento-1.0/benchmarks/results/a800/action_gaps.csv) contains per-task means and interval counts. Use the two `task=all` rows for the README. Each system averages all its intervals before rounding.

**Local check.** Use [one pair or repeated pairs](quickstart.md#2-rua) for a fixed task and initial state. The default `step-v1` seeds observation IDs. Images, actions and responses are generated live. Add `--legacy` for asynchronous sampling. Either way, `--compare` measures only the first five replans per episode.

| Metric | Field in `evaluation/profile/summary.json` |
|---|---|
| Action gap including camera capture | `first5.raw.mean` |
| Planner prefill excluding prefix work done in advance | `first5.model.prefill_ms.mean` |
| Planner decode from first to last token | `first5.model.decode_ms.mean` |

Check [both episodes](correctness.md#3-rua) before using `paired.json`. A series averages each backend's per-run means before dividing. The runner stops at the first failure and keeps the logs. See `REPORT.md` and `comparison.csv` for each pair.

**Offline check.** With just Bash and Python 3, validate the [archived task 0, seed 0 records](../RUA/Lento-1.0/benchmarks/results/a800/step-v1/) and recompute their paired metrics. These are separate from the all-task results.

```bash
bash RUA/Lento-1.0/scripts/run.sh --report
```

## 3. Closed-loop success

Use the [simulator](../VLA/GR00T-N1.7/scripts/rollouts.py) on one allocated GPU with EGL. It prepares the fine-tuned checkpoint, dependencies and [LIBERO assets](models.md#1-vla). No queue or clock changes are required.

```bash
python3 VLA/GR00T-N1.7/scripts/quickstart.py --gpu 4090 --libero
```

- For a short diagnostic, append `--tasks 0 --episodes 1`. For the full score require `COMPLETED:`, `full_suite=true` and `total=500`. Read `successes` and `success_rate` and inspect `libero10/task-*.json`. The [4090 record](../VLA/GR00T-N1.7/docs/results/4090/libero10.json) reports 448/500 (89.6%) over 10 tasks × 50 initial states, eight actions per query and a 520-step limit.
- On RTX 5090, `--gpu 5090 --libero` evaluates `5090_best` with the [bundled calibration](../VLA/GR00T-N1.7/RTX-5090/config/calibration_libero.json). Add `--policy eager` for BF16. [LIBERO-10 results](../VLA/GR00T-N1.7/docs/results/5090/libero10.json).

To pair successes with a local reference, repeat the full run with `--policy eager` on either GPU. On the 4090, `--policy base` selects the BF16 graph instead. The stock 4090 policy samples noise on the GPU, so matching episode seeds does not guarantee identical noise tensors. Set `BASE` and `BEST` to the two run directories and compare matching tasks, initial states and seeds.

```bash
python3 VLA/GR00T-N1.7/RTX-4090/scripts/compare.py "$BASE/libero10" "$BEST/libero10" --out "$BEST/paired.json"
```

## 4. External baselines

For TensorRT, FlashRT and APXINF on 4090, follow the [build requirements](../VLA/GR00T-N1.7/RTX-4090/baselines/README.md). On a reserved GPU with clock permissions, run from the repository root.

```bash
python3 VLA/GR00T-N1.7/scripts/quickstart.py --gpu 4090 --baselines all --lock-clocks --libero
```

Choose `tensorrt`, `flashrt` or `apxinf` instead of `all` for one runtime. Omit `--libero` for checks and timing alone. For a short check, append `--tasks 2 --episodes 1 --rounds 4` to the command above.

In `summary.json`, check `results` per runtime. A full run has 20 frames, 2,000 calls per scope and 500 episodes with a 720-step cap. Record [action outliers](correctness.md#2-vla) separately. Compare E2E P50 at matched clocks and divide by the local `4090_best` P50 for speedup.

The README uses the [original comparison](../VLA/GR00T-N1.7/docs/results/4090/baselines.json). A [full replay](../VLA/GR00T-N1.7/docs/results/4090/baseline-replay.json) with regenerated calibration frames changed one FlashRT outcome.
