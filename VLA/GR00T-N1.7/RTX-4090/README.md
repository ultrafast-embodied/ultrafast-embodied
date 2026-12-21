# GR00T N1.7 · RTX 4090 · 4090_best

[GR00T N1.7](../README.md) · [Quick Start](../docs/quickstart.md) · [Kernels](kernels/candidate.py) · [Runtime](src/runtime.py) · [CUDA Graph](src/native/graph.cu) · [Tests](tests)

This SM89 implementation uses the GR00T-N1.7-LIBERO `libero_10` checkpoint. All 32 denoising blocks use full-width attention and feed-forward projections without low-rank factorization. The vision backbone uses BF16. The language backbone and conditioning projections use mostly INT8, and the main projections in the action denoiser use FP8. See the [block interfaces (in Chinese)](src/BLOCK_INTERFACES.md), [model definition](src/model.py), and [variant selector](config/variant).

## 1. Run and verify

Reserve one RTX 4090, configure [model access](../docs/quickstart.md#2-host-and-access) and run from `VLA/GR00T-N1.7/`.

```bash
python3 scripts/quickstart.py --gpu 4090
```

The launcher uses the [bundled calibration](config/calibration) and [fixed frames](config/held_frames). It stages a fresh runtime outside the checkout and builds the native libraries. Append `--setup-only` for preparation, `--verify-only` for action checks or `--libero` for [closed-loop trials](../../../docs/benchmark.md#3-closed-loop-success) without a queue.

The [numerical checks](tests/check_frames.py) compare BF16 graph outputs against an independent eager reference. The optimized path checks intermediate features, four denoising steps, replay and [decoded actions](tests/limits.json). These checks run outside timing. [Ultrafast-Bench checksums](tests/ultrafast/SHA256SUMS) cover the third-party scripts.

For a matched run on an exclusively reserved GPU with clock permissions, use the following command.

```bash
python3 scripts/quickstart.py --gpu 4090 --lock-clocks
```

The default [benchmark](tests/bench.py) times [PyTorch CUDA Graph](tests/original_gr00t.py) first, then `4090_best`. The graph baseline captures the BF16 backbone and four denoising steps with fixed shapes. Preprocessing and action decoding stay on the CPU. The paired reports retain the key `original_gr00t` for this graph baseline.

Run [GR00T Official](tests/official.py) separately to measure the unmodified Isaac policy. The following commands run a full timing pass, a short action check and one closed-loop episode, respectively.

```bash
python3 scripts/quickstart.py --gpu 4090 --baselines official --lock-clocks
python3 scripts/quickstart.py --gpu 4090 --baselines official --verify-only --tasks 0
python3 scripts/quickstart.py --gpu 4090 --libero --policy eager --tasks 0 --episodes 1
```

The end-to-end timer covers `Gr00tPolicy.get_action`, including validation, CPU preprocessing and decoded CPU actions. The model timer starts with GPU inputs and synchronizes after `model.get_action`. Before timing, the harness checks that both paths return matching actions. The policy generates its own noise on the GPU. Both runs use the same seeds, but the paired graph run supplies CPU-generated noise, so the tensors can differ.

| Setting | Timing protocol |
|---|---|
| Clock | `--lock-clocks` sets 2520 MHz with `nvidia-smi` and resets on exit. `--strict-clocks` checks an existing lock. Default runs observe only. |
| Inputs | Ten tasks, two frames each, initial state 7, queries 0 and 8. BF16 noise seeds 80504–80523 in task and query order. |
| Process | One fresh process per task and runtime, four CPU threads and one interop thread |
| Timing | Ten warmups, then 100 calls per frame and scope. Alternate scope order and pool 2,000 samples per scope. |
| End-to-end | CPU observations through decoded CPU actions |
| Model | Stage inputs before the timer, run the model and synchronize the GPU. The optimized graph also includes device preprocessing and decoding. |

`summary.json` reports P50, P95 and clocks. The paired run also reports speedup and an action comparison at the timing seeds (`timing_actions`). Official runs use `latency.gr00t_official` and record the maximum difference between the two execution paths. Both write raw timings to `measurements.json`. Use `--rounds N` to change the number of measured calls per frame. Short runs are diagnostic.

To [build and evaluate TensorRT, FlashRT and APXINF](baselines/README.md), use CUDA 12.8, Rust and Cargo. The following short check uses two held frames and one live episode per runtime.

```bash
python3 scripts/quickstart.py --gpu 4090 --baselines all --libero --tasks 2 --episodes 1 --rounds 4
```

For the full comparison, remove `--tasks 2 --episodes 1 --rounds 4` and add `--lock-clocks` on an exclusive card with clock permissions.

## 2. Results

At 2520 MHz, [`4090_best`](../docs/results/4090/summary.json) measured **10.200 ms** end to end and **10.120 ms** for the model. It succeeded in [448 of 500 LIBERO-10 episodes](../docs/results/4090/libero10.json) (89.6%).

| Baseline | E2E P50 (ms) | Model P50 (ms) | E2E speedup of `4090_best` |
|---|---:|---:|---:|
| [GR00T Official](../docs/results/4090/official.json) | 47.209 | 44.900 | **4.63×** |
| [PyTorch CUDA Graph](../docs/results/4090/summary.json) | 30.890 | 29.036 | **3.03×** |
| [FlashRT](../docs/results/4090/baselines.json) | 18.299 | 16.424 | **1.79×** |

The [official timing samples](../docs/results/4090/official-measurements.json) come from a separate run on the same 20 observations. All staged actions matched the public policy output exactly. The 447/500 closed-loop score belongs to PyTorch CUDA Graph. GR00T Official has no published 500-episode score.

The [fixed-seed checks](../docs/results/4090/measurements.json) passed on all 20 frames. With timing seeds, decoded actions met the limits on 20/20 frames against the independent eager reference and 19/20 against PyTorch CUDA Graph. On [80 additional observations](../docs/results/4090/additional-checks.json), all decoded actions passed and 57 passed all checks. The other 23 exceeded the 4% vision-language feature error limit.

## 3. Manual staging

For integration with an existing host queue, [stage.py](scripts/stage.py) can also assemble a standalone runtime without using the GPU.

```bash
work=$(mktemp -d)
python3 RTX-4090/scripts/stage.py "$work/results"
```

The staged directory includes calibration tables, test frames, [LICENSE](../../../LICENSE), [NOTICE](../../../NOTICE) and the [third-party licenses](../licenses/). To use an existing release bundle, append `--bundle "$bundle"` with `bundle` pointing to the parent of `source code/kernels/`. Alternatively set `LIBERO_BUNDLE_ROOT` to the parent of the `4090_best` bundle.

## 4. Manual queue integration

Use this path only when running the [staged runtime](#3-manual-staging) with the existing FIFO queue and permission to lock GPU clocks. The standard quick start does not need this queue or clock controls. Set the paths in the same shell used for staging.

| Variables | Purpose |
|---|---|
| `ASSETS`, `CHECKPOINT` | Parent of `held_frames/` and directory containing the LIBERO-10 weights |
| `GROOT_PY`, `GROOT_PACKAGES`, `CUDA_HOME` | Python 3.12 executable, optional additional package directory, and toolkit root |
| `ISAAC`, `COSMOS` | Pinned Isaac-GR00T checkout and full Cosmos-Reason2-2B snapshot |
| `LIBERO_QUEUE_CLIENT`, `LIBERO_QUEUE_DIR` | Shared queue script and queue directory. `QUEUE` and `QDIR` override them individually. |

With `CHECKPOINT` and the other external paths exported, point `ASSETS` at the staged observations.

```bash
export ASSETS="$work/results/source code"
ROUNDS=100 bash "$work/results/run.sh"
```

See [env.sh](scripts/env.sh) for defaults. The default manual run directory is `$work/process/runs/`. Stage again in a new directory after editing the code.
