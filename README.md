# ![UltraFast Embodied](docs/assets/wordmark.svg)

<p align="center">
  <a href="README.md" aria-current="page"><img src="docs/assets/nav/english-active.svg" alt="English"></a><a href="README.zh-CN.md"><img src="docs/assets/nav/chinese.svg" alt="简体中文"></a>
  <a href="VLA/README.md"><img src="docs/assets/nav/vla.svg" alt="VLA"></a>
  <a href="RUA/README.md"><img src="docs/assets/nav/rua.svg" alt="RUA"></a>
  <a href="#2-build-and-run"><img src="docs/assets/nav/build.svg" alt="Build and run"></a>
  <a href="docs/README.md"><img src="docs/assets/nav/guide.svg" alt="Agent guide"></a>
</p>

<p align="center">
  <a href="https://ultrafast-embodied.github.io/"><img src="docs/assets/project-page.svg" alt="Visit the UltraFast Embodied Project Page"></a>
  <a href="docs/quickstart.md"><img src="docs/assets/quickstart.svg" alt="Quick start guide"></a>
</p>

![GR00T N1.7 end-to-end latency with FlashRT and UltraFast on RTX 4090 is 18.299 vs. 10.200 ms (1.79×) and on RTX 5090 is 11.6412 vs. 4.7207 ms (2.47×). On eight A800s, the Lento 1.0 mean action gap falls from 1,594.5 ms with the official vLLM runtime to 778.1 ms with UltraFast (2.05×).](docs/assets/speedup-overview.svg)

This repository provides two high-performance inference frameworks for embodied AI.

- **[VLA](VLA/README.md)** runs the GR00T N1.7 vision-language-action policy on a single RTX 4090 or RTX 5090. The model turns camera images, robot state and language instructions into action sequences using CUDA and Triton kernels.
- **[RUA](RUA/README.md)** runs the Lento 1.0 robot-use agent on eight A800 80 GB GPUs. The planner and observer share model weights and use speculative decoding, optimized prefill and frame reuse to shorten action gaps.

## 1. Results

### 1.1. VLA

#### GR00T N1.7

![VLA end-to-end speedup over FlashRT on RTX 4090 (1.79×) and RTX 5090 (2.47×).](docs/assets/vla-speedup.svg)

End-to-end latency covers one request from CPU inputs to decoded actions on the CPU, with two 256 × 256 images and four denoising steps. LIBERO-10 success comes from a separate closed-loop evaluation of 10 tasks with 50 episodes each.

| GPU and runtime | End-to-end latency (ms) | Model latency (ms) | Speedup vs. FlashRT | LIBERO-10 success |
|---|---:|---:|---:|---:|
| [RTX 4090 · 4090_best](VLA/GR00T-N1.7/RTX-4090/README.md) | [**10.200**](VLA/GR00T-N1.7/docs/results/4090/summary.json) | 10.120 | 1.79× | [448/500 (89.6%)](VLA/GR00T-N1.7/docs/results/4090/libero10.json) |
| [RTX 5090 · 5090_best](VLA/GR00T-N1.7/RTX-5090/README.md) | [**4.7207**](VLA/GR00T-N1.7/docs/results/5090/summary.json) | 4.6281 | 2.47× | [447/500 (89.4%)](VLA/GR00T-N1.7/docs/results/5090/libero10.json) |

On the RTX 4090, `4090_best` takes **10.200 ms** end to end. That is **4.63×** faster than [GR00T Official](VLA/GR00T-N1.7/docs/results/4090/official.json) (47.209 ms), **3.03×** faster than [PyTorch CUDA Graph](VLA/GR00T-N1.7/docs/results/4090/summary.json) (30.890 ms) and **1.79×** faster than [FlashRT](VLA/GR00T-N1.7/docs/results/4090/baselines.json) (18.299 ms).

The 4090 reports the median over 20 observations at 2520 MHz. The 5090 latency gives equal weight to 149 and 155 tokens. [Quick Start](docs/benchmark.md#1-vla) uses the GR00T-N1.7-LIBERO fine-tuned checkpoint on both GPUs and pools 2,000 calls per runtime. [Benchmark settings](VLA/GR00T-N1.7/README.md#2-results)

### 1.2. RUA

#### Lento 1.0

![RUA on eight A800s cuts the mean action gap from 1,594.5 ms to 778.1 ms, a 2.05× speedup over Lento Official (vLLM).](docs/assets/rua-speedup.svg)

8 × A800 80 GB, BF16, TP8, two cameras and an asynchronous Observer. LIBERO-10, 10 tasks × 5 matched starts per system (100 episodes total). Action gaps include camera capture and exclude motion. [Timing details](RUA/Lento-1.0/benchmarks/README.md#2-timing)

| Metric | Lento Official (vLLM) | UltraFast (RUA) | Speedup |
|---|---:|---:|---:|
| Mean action gap | 1,594.5 ms | 778.1 ms | **2.05×** |

For the [single-task check](docs/benchmark.md#2-rua), run `bash RUA/Lento-1.0/scripts/run.sh --report` from the repository root with Bash and Python 3. It recomputes **2.42×** from three archived pairs on task 0, seed 0, using the first five replans per episode (`step-v1`). The **2.05×** above uses all intervals across 100 episodes. Only task means and interval counts are available for that experiment.

## 2. Build and run

Linux x86-64 · Python 3.12 with `venv` · Git · Bash · g++. The first run installs dependencies and builds the kernels.

| Project | GPU | CUDA requirement | PyTorch | Models and data |
|---|---|---|---|---|
| VLA | 1 × RTX 4090 | Toolkit 12.x (tested with 12.4) | 2.9.0+cu128 | GR00T-N1.7-LIBERO |
| VLA | 1 × RTX 5090 | Toolkit 13.0 | 2.9.0+cu128 | GR00T-N1.7-LIBERO |
| RUA | 8 × A800 80 GB | Driver with CUDA 13 support | 2.13.0 | [Lento 1.0 and related models](RUA/Lento-1.0/docs/models.json), LIBERO assets |

Run from the repository root after [installing system packages](docs/environment.md).

```bash
git clone https://github.com/ultrafast-embodied/ultrafast-embodied.git
cd ultrafast-embodied
```

### 2.1. VLA

[Enable access to GR00T and Cosmos-Reason2-2B](VLA/GR00T-N1.7/docs/quickstart.md#2-host-and-access), then run the command for your GPU. On multi-GPU hosts, select one device with `CUDA_VISIBLE_DEVICES` first.

```bash
python3 VLA/GR00T-N1.7/scripts/quickstart.py --gpu 4090
python3 VLA/GR00T-N1.7/scripts/quickstart.py --gpu 5090
```

Omit `--gpu` to detect the single visible GPU. Use `--check` for local files, `--setup-only` for the environment or `--verify-only` for numerical checks. The [default run](docs/quickstart.md#1-vla) also measures latency and prints the path to `summary.json`.

On an exclusive 4090 with clock permissions, add `--lock-clocks` to time PyTorch CUDA Graph and then `4090_best` at 2520 MHz. Use `--baselines official` for a separate run of the stock GR00T policy. Both GPUs use the same 20 bundled LIBERO observations. See [5090 comparisons](VLA/GR00T-N1.7/RTX-5090/README.md), [closed-loop success](docs/benchmark.md#3-closed-loop-success) and [4090 baselines](docs/benchmark.md#4-external-baselines).

Choose one command for the comparison and LIBERO-10. The [4090 suite](VLA/GR00T-N1.7/RTX-4090/baselines/README.md) tests TensorRT, FlashRT and APXINF with CUDA 12.8, Rust and Cargo. The [5090 suite](VLA/GR00T-N1.7/RTX-5090/README.md#compare-runtimes-and-profile-blocks) times five runtimes and profiles three with CUDA 13.0 and CMake. Omit `--libero` to skip simulation or add `--smoke` for task 0.

```bash
python3 VLA/GR00T-N1.7/scripts/quickstart.py --gpu 4090 --baselines all --libero
python3 VLA/GR00T-N1.7/scripts/quickstart.py --gpu 5090 --baselines all --libero
```

### 2.2. RUA

Run `python3 scripts/prepare_data.py rua` once or set `VLA_MODELS` and `LIBERO_ASSETS` to [existing data](docs/models.md#2-rua). [Setup guide in Chinese](RUA/Lento-1.0/docs/QUICKSTART.md) · [Kernel build](RUA/Lento-1.0/8x-A800-80GB/kernels/README.md)

```bash
bash RUA/Lento-1.0/scripts/run.sh --check        # Build and check 35 shared libraries
TASK=0 SEED=0 bash RUA/Lento-1.0/scripts/run.sh --compare
```

Append `--repeat 3` to `--compare` to run three live pairs with the archived settings.

`--check` also builds and loads FlashInfer TopK from a clean cache without GPU inference. The [single-task check](docs/benchmark.md#2-rua) runs vLLM then RUA with `step-v1`. The table above covers all tasks with asynchronous sampling. Both episodes must pass before the runner writes `RUA/Lento-1.0/runs/comparison-*/results.md`.

## 3. Citation

To cite UltraFast Embodied, use the entry below. For experimental results, include the source version, the GPU and the checkpoint.

```bibtex
@misc{ultrafastEmbodied2026,
  author = {{UltraFast Embodied contributors}},
  title  = {{UltraFast Embodied} --- {GR00T N1.7} and {Lento 1.0} inference on {LIBERO}},
  year   = {2026},
  url    = {https://github.com/ultrafast-embodied/ultrafast-embodied}
}
```

[VLA references](VLA/GR00T-N1.7/README.md#32-projects-and-papers) cover Isaac-GR00T, Cosmos, NaiveRT and LIBERO. [RUA references](RUA/Lento-1.0/README.md#3-license-and-citation) cover Lento, RPent, RUAInfer, DFlash2, RLinf and vLLM. See also the citation files for [VLA](VLA/GR00T-N1.7/CITATION.cff) and [RUAInfer](RUA/Lento-1.0/runtime/RUAInfer/CITATION.cff).

## 4. Licenses

Original code in VLA and RUA is licensed under [Apache-2.0](LICENSE). Third-party code, model weights, datasets and simulation assets retain their respective terms. See [NOTICE](NOTICE), [GR00T licenses](VLA/GR00T-N1.7/README.md#4-license) and [Lento licenses](RUA/Lento-1.0/README.md#3-license-and-citation).

Built on NVIDIA Cosmos.
