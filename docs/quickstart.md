# Quick start

Run from the repository root after checking the [environment](environment.md) and [inputs](models.md). For checks without GPU inference, use [these commands](correctness.md#1-before-inference).

## 1. VLA

Select one allocated GPU with `CUDA_VISIBLE_DEVICES` on a shared host. Run **one** command.

**RTX 4090**

```bash
python3 VLA/GR00T-N1.7/scripts/quickstart.py --gpu 4090
```

**RTX 5090**

```bash
python3 VLA/GR00T-N1.7/scripts/quickstart.py --gpu 5090
```

1. The [launcher](../VLA/GR00T-N1.7/scripts/quickstart.py) checks bundled inputs, the GPU and CUDA Toolkit. It creates or reuses a Python environment and fetches the pinned source and weights if missing.
2. On 4090 it stages the runtime, builds kernels and times PyTorch CUDA Graph before `4090_best`. Add `--baselines official` to time the stock GR00T policy separately. For [matched 2520 MHz runs](benchmark.md#1-vla), add `--lock-clocks` on an exclusive GPU with clock permissions. On 5090 it compares decoded actions and measures end-to-end latency for PyTorch Eager (BF16) and `5090_best` on 20 observations.
3. Open `results.md` in the printed run directory for timings. Check `summary.json` for [action errors](correctness.md#2-vla). A `WARNING` flags action errors. Check the numerical report separately from the timing and simulation results.

Use the same options on either card. Run one command at a time.

| Goal | Option | What runs |
|---|---|---|
| Check files | `--check` | CPU only, no downloads |
| Build | `--setup-only` | Environment, inputs and native libraries |
| Check actions | `--verify-only` | [Decoded action checks](correctness.md#2-vla), no timing |
| One closed-loop episode | `--libero --tasks 0 --episodes 1` | Optimized policy on task 0 |
| Short comparison | `--baselines all --smoke` | Task 0, two observations |
| Full comparison | `--baselines all` | All 10 tasks, no simulation |
| Comparison and simulation | `--baselines all --libero` | Comparison plus the simulator runs below |

```bash
python3 VLA/GR00T-N1.7/scripts/quickstart.py --gpu 4090 --baselines all --smoke
python3 VLA/GR00T-N1.7/scripts/quickstart.py --gpu 5090 --baselines all --smoke
```

- [4090](../VLA/GR00T-N1.7/RTX-4090/baselines/README.md) builds TensorRT, FlashRT and APXINF with CUDA 12.8, Rust and Cargo. `--libero` evaluates each vendor runtime.
- [5090](../VLA/GR00T-N1.7/RTX-5090/README.md#compare-runtimes-and-profile-blocks) uses CUDA 13.0 and CMake. It checks `5090_best`, compares five runtimes and profiles three. `--libero` evaluates `5090_best` only.

Append `--libero` to either short comparison for one episode per evaluated policy. For a standalone 500-episode evaluation, use `--libero` alone. See [published and local timing protocols](benchmark.md#1-vla).

## 2. RUA

After [installing host packages](environment.md), use [existing data](models.md#2-rua) or run `python3 scripts/prepare_data.py rua` once from the repository root.

```bash
bash RUA/Lento-1.0/scripts/run.sh --check
```

The [runner](../RUA/Lento-1.0/scripts/run.sh) configures missing dependencies, builds and verifies 35 libraries, loads FlashInfer TopK from a clean build and tests the simulator and runtime. For setup only, stop at the [success messages](correctness.md#1-before-inference).

Choose one command on eight idle A800 80 GB GPUs.

| Goal | Command |
|---|---|
| One optimized episode | `TASK=0 SEED=0 bash RUA/Lento-1.0/scripts/run.sh` |
| One vLLM episode | `TASK=0 SEED=0 bash RUA/Lento-1.0/scripts/run.sh --vllm` |
| Check vLLM then RUA | `TASK=0 SEED=0 bash RUA/Lento-1.0/scripts/run.sh --compare` |
| Repeat the paired check | `TASK=0 SEED=0 bash RUA/Lento-1.0/scripts/run.sh --compare --repeat 3` |

Each episode starts fresh services, runs LIBERO, shuts down and [validates the episode](correctness.md#3-rua). Busy GPUs cause exit code 3 unless you append `--wait`. Add `--legacy` for asynchronous sampling. The default `step-v1` waits for the Observer at fixed steps.

Only a valid pair produces `results.md` and `paired.json` under `RUA/Lento-1.0/runs/comparison-*/`. A completed series also writes `series-*/summary.json` and `results.md`. See [benchmark scopes and offline checks](benchmark.md#2-rua).
