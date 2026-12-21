# VLA · Vision-language-action models

[Repository overview](../README.md) · [GR00T N1.7](GR00T-N1.7/README.md) · [Baseline comparisons](GR00T-N1.7/README.md#2-results) · [Agent guide](../docs/README.md)

## 1. Results

For GR00T N1.7, end-to-end speedups over FlashRT are **1.79×** on the RTX 4090 and **2.47×** on the RTX 5090. Both closed-loop evaluations used LIBERO weights.

Batch size 1 · two 256 × 256 RGB images · four denoising steps. End-to-end timing starts with inputs on the CPU and ends when decoded actions return to the CPU. LIBERO-10 success covers 10 tasks × 50 episodes. A dash means no result was reported.

### 1.1. RTX 4090

[GR00T-N1.7-LIBERO](https://huggingface.co/nvidia/GR00T-N1.7-LIBERO) · 20 fixed observations · 2,000 calls per runtime at 2520 MHz.

- `4090_best` achieves **4.63×** end-to-end speedup over [GR00T Official](GR00T-N1.7/docs/results/4090/official.json), **3.03×** over [PyTorch CUDA Graph](GR00T-N1.7/docs/results/4090/summary.json) and **1.79×** over FlashRT.
- GR00T Official runs the default policy with native GPU noise generation. The graph baseline captures the model with fixed shapes and staged noise. Only the graph baseline has a published closed-loop score for GR00T.
- LIBERO-10 · Up to 520 steps per episode for `4090_best` and 720 for the [four baselines](GR00T-N1.7/docs/results/4090/baselines.json).

| Runtime | End-to-end latency (ms) | Model latency (ms) | LIBERO-10 success |
|---|---:|---:|---:|
| GR00T Official | 47.209 | 44.900 | — |
| PyTorch CUDA Graph | 30.890 | 29.036 | 447/500 (89.4%) |
| TensorRT | 22.811 | 21.039 | 447/500 (89.4%) |
| FlashRT | 18.299 | 16.424 | 446/500 (89.2%) |
| APXINF | 23.014 | 20.640 | 455/500 (91.0%) |
| **[4090_best](GR00T-N1.7/RTX-4090/README.md)** | **10.200** | **10.120** | [448/500 (89.6%)](GR00T-N1.7/docs/results/4090/libero10.json) |

The table shows the original measurements. In a [full replay](GR00T-N1.7/docs/results/4090/baseline-replay.json) with the bundled calibration frames, FlashRT scored 445/500. TensorRT and APXINF matched their original counts.

### 1.2. RTX 5090

[Reported latency](GR00T-N1.7/docs/results/5090/summary.json) gives equal weight to 149 and 155 tokens with unlocked GPU clocks and one CPU thread. [Quick Start](../docs/benchmark.md#1-vla) uses the GR00T-N1.7-LIBERO fine-tuned checkpoint and pools calls across 10 tasks. The [action check](GR00T-N1.7/docs/results/5090/action-checks.json) passed 15/20 frames. Closed-loop success is measured separately.

| Runtime | End-to-end (ms) | GPU model (ms) | LIBERO-10 success |
|---|---:|---:|---:|
| PyTorch Eager | 125.4972 | 123.0708 | — |
| PyTorch CUDA Graph | 27.6729 | 24.2404 | — |
| TensorRT Optimized | 23.7355 | 19.1566 | — |
| FlashRT NVFP4 | 11.6412 | 7.8968 | — |
| **[5090_best](GR00T-N1.7/RTX-5090/README.md)** | **4.7207** | **4.6281** | **[447/500 (89.4%)](GR00T-N1.7/docs/results/5090/libero10.json)** |

## 2. Quick start

| Model | GPU | CUDA Toolkit |
|---|---|---|
| GR00T N1.7 | [1 × RTX 4090](GR00T-N1.7/RTX-4090/README.md) | 12.x |
| GR00T N1.7 | [1 × RTX 5090](GR00T-N1.7/RTX-5090/README.md) | 13.0 |

Use Linux x86-64, Python 3.12 and [GR00T and Cosmos access](GR00T-N1.7/docs/quickstart.md#2-host-and-access). From `VLA/`, run the command for your GPU.

```bash
python3 GR00T-N1.7/scripts/quickstart.py --gpu 4090
python3 GR00T-N1.7/scripts/quickstart.py --gpu 5090
```

Add `--baselines all` for [three vendor baselines on 4090](GR00T-N1.7/RTX-4090/baselines/README.md) (CUDA 12.8, Rust and Cargo) or [five-way timing and block profiles on 5090](GR00T-N1.7/RTX-5090/README.md#compare-runtimes-and-profile-blocks) (CUDA 13.0 and CMake). Append `--smoke` for task 0 or `--libero` for simulation. On 4090, `--baselines official` runs stock GR00T separately.

The [launcher](../docs/quickstart.md#1-vla) prepares weights and kernels, compares actions and times inference. Use `--check` for bundled files, `--setup-only` for setup or `--verify-only` for numerical checks. The full run prints the path to `summary.json` and writes `results.md` alongside it.

On an exclusive 4090 with clock permissions, add `--lock-clocks` for [PyTorch CUDA Graph followed by 4090_best at 2520 MHz](../docs/benchmark.md#1-vla). Run [LIBERO-10 success trials](../docs/benchmark.md#3-closed-loop-success) separately with `--libero`.

The launcher detects a single visible GPU if you omit `--gpu`. On multi-GPU hosts, use `CUDA_VISIBLE_DEVICES` to select one device. See the [quick start](GR00T-N1.7/docs/quickstart.md) for offline setup, input checks and reports.

[Citation](GR00T-N1.7/CITATION.cff) · [License](../LICENSE) · [Notices](../NOTICE) · [Third-party licenses](GR00T-N1.7/licenses/)
