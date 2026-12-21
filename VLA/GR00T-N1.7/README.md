# GR00T N1.7 · LIBERO

[VLA](../README.md) · [中文说明](docs/overview.zh-CN.md) · [Quick Start](docs/quickstart.md) · [RTX 4090](RTX-4090/README.md) · [RTX 5090](RTX-5090/README.md)

Single-GPU inference for GR00T N1.7 with mixed-precision CUDA and Triton kernels.

## 1. Quick Start

Linux x86-64 · Python 3.12 with `venv` and development headers · Git · Bash · C++17

| Requirement | 1 × RTX 4090 (SM89) | 1 × RTX 5090 (SM120) |
|---|---|---|
| CUDA Toolkit | 12.x (tested with 12.4) | 13.0 |
| PyTorch / Triton | 2.9.0+cu128 / 3.5.0 | 2.9.0+cu128 / 3.5.0 |
| Checkpoint | [GR00T-N1.7-LIBERO](https://huggingface.co/nvidia/GR00T-N1.7-LIBERO) | [GR00T-N1.7-LIBERO](https://huggingface.co/nvidia/GR00T-N1.7-LIBERO) |
| [Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B) | Full checkpoint for timing | Full checkpoint |
| Benchmark inputs | 20 fixed LIBERO-10 frames | 20 fixed LIBERO-10 frames |

[Enable model access](docs/quickstart.md#2-host-and-access) and run one command from `VLA/GR00T-N1.7/`. On multi-GPU hosts, select a device with `CUDA_VISIBLE_DEVICES`.

```bash
python3 scripts/quickstart.py --gpu 4090
python3 scripts/quickstart.py --gpu 5090
```

Omit `--gpu` for automatic detection. Use `--check` for bundled files, `--setup-only` to prepare the runtime or `--verify-only` to check actions without timing. On an exclusive 4090 with clock permissions, add `--lock-clocks` for PyTorch CUDA Graph followed by `4090_best` at 2520 MHz. [Offline setup](docs/quickstart.md) · [LIBERO-10 evaluation](../../docs/benchmark.md#3-closed-loop-success)

Add `--baselines all` for [three vendor baselines on 4090](RTX-4090/baselines/README.md) (CUDA 12.8, Rust and Cargo) or [five-way timing and block profiles on 5090](RTX-5090/README.md#compare-runtimes-and-profile-blocks) (CUDA 13.0 and CMake). Append `--smoke` for task 0 or `--libero` for simulation. On 4090, `--baselines official` runs stock GR00T separately.

Use the `summary.json` path printed at the end of the run for [correctness checks](../../docs/correctness.md#2-vla) and [latency comparisons](../../docs/benchmark.md#1-vla).

## 2. Results

Batch size 1 · two 256 × 256 RGB images · four denoising steps. End-to-end timing starts with inputs on the CPU and ends when decoded actions return to the CPU. LIBERO-10 success covers 10 tasks × 50 episodes. A dash means no result was reported.

### 2.1. RTX 4090

[GR00T-N1.7-LIBERO](https://huggingface.co/nvidia/GR00T-N1.7-LIBERO) · 20 fixed observations · 2,000 calls per runtime at 2520 MHz.

- `4090_best` achieves **4.63×** end-to-end speedup over [GR00T Official](docs/results/4090/official.json), **3.03×** over [PyTorch CUDA Graph](docs/results/4090/summary.json) and **1.79×** over FlashRT.
- GR00T Official runs the default policy with native GPU noise generation. The graph baseline captures the model with fixed shapes and staged noise. Only the graph baseline has a published closed-loop score for GR00T.
- LIBERO-10 · Up to 520 steps per episode for `4090_best` and 720 for the [four baselines](docs/results/4090/baselines.json).

| Runtime | End-to-end latency (ms) | Model latency (ms) | LIBERO-10 success |
|---|---:|---:|---:|
| GR00T Official | 47.209 | 44.900 | — |
| PyTorch CUDA Graph | 30.890 | 29.036 | 447/500 (89.4%) |
| TensorRT | 22.811 | 21.039 | 447/500 (89.4%) |
| FlashRT | 18.299 | 16.424 | 446/500 (89.2%) |
| APXINF | 23.014 | 20.640 | 455/500 (91.0%) |
| **[4090_best](RTX-4090/README.md)** | **10.200** | **10.120** | [448/500 (89.6%)](docs/results/4090/libero10.json) |

The table shows the original measurements. In a [full replay](docs/results/4090/baseline-replay.json) with the bundled calibration frames, FlashRT scored 445/500. TensorRT and APXINF matched their original counts.

### 2.2. RTX 5090

[Reported latency](docs/results/5090/summary.json) gives equal weight to 149 and 155 tokens with unlocked GPU clocks and one CPU thread. [Quick Start](../../docs/benchmark.md#1-vla) uses the GR00T-N1.7-LIBERO fine-tuned checkpoint and pools calls across 10 tasks. The [action check](docs/results/5090/action-checks.json) passed 15/20 frames. Closed-loop success is measured separately.

| Runtime | End-to-end (ms) | GPU model (ms) | LIBERO-10 success |
|---|---:|---:|---:|
| PyTorch Eager | 125.4972 | 123.0708 | — |
| PyTorch CUDA Graph | 27.6729 | 24.2404 | — |
| TensorRT Optimized | 23.7355 | 19.1566 | — |
| FlashRT NVFP4 | 11.6412 | 7.8968 | — |
| **[5090_best](RTX-5090/README.md)** | **4.7207** | **4.6281** | **[447/500 (89.4%)](docs/results/5090/libero10.json)** |

## 3. Citation

### 3.1. Cite this software

Use [CITATION.cff](CITATION.cff) or the BibTeX entry below. For benchmarks, include the commit, GPU, and checkpoint.

```bibtex
@misc{ultrafastEmbodiedVla2026,
  author = {{UltraFast Embodied contributors}},
  title  = {{UltraFast Embodied} --- {GR00T N1.7} inference on {RTX 4090} and {RTX 5090}},
  year   = {2026},
  url    = {https://github.com/ultrafast-embodied/ultrafast-embodied}
}
```

### 3.2. Projects and papers

- **Model.** [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) provides the reference model and processor. See the [GR00T N1 paper](https://arxiv.org/abs/2503.14734) and [Cosmos-Reason2-2B backbone](https://huggingface.co/nvidia/Cosmos-Reason2-2B).
- **Runtime.** The kernels use [PyTorch](https://github.com/pytorch/pytorch) and [Triton](https://github.com/triton-lang/triton). The 4090 implementation uses [FlashAttention-2](https://github.com/Dao-AILab/flash-attention) ([paper](https://arxiv.org/abs/2307.08691)). The 5090 implementation includes work from [NaiveRT](https://github.com/NaiveAI-Labs/NaiveRT).
- **Evaluation.** [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) ([paper](https://arxiv.org/abs/2306.03310)) provides the simulation tasks. The 4090 numerical checks use [Ultrafast-Bench](https://github.com/ultrafast-bench/ultrafast-bench).

## 4. License

Original code is licensed under [Apache-2.0](../../LICENSE). Model weights are subject to the [NVIDIA Open Model License](licenses/NVIDIA-Open-Model.txt). See [NOTICE](../../NOTICE) and [third-party licenses](licenses/) for attribution and redistribution terms.

Built on NVIDIA Cosmos
