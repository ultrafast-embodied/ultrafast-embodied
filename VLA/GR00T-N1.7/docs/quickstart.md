# Quick Start · GR00T N1.7 on one GPU

Run `cd VLA/GR00T-N1.7` from the repository root before following this guide.

## 1. Start the benchmark

The [default run](../../../docs/quickstart.md#1-vla) prepares weights and builds kernels, then checks actions and records latency. Both GPUs use the same 20 fixed LIBERO observations. [Pass criteria](../../../docs/correctness.md#2-vla) · [Reproducing results](../../../docs/benchmark.md#1-vla)

On a Linux host with one reserved RTX 4090 or RTX 5090 and [the prerequisites below](#2-host-and-access), run the following command.

```bash
python3 scripts/quickstart.py
```

The [launcher](../scripts/quickstart.py) detects the GPU and runs setup, correctness checks, and end-to-end timing. Use `--gpu 4090` or `--gpu 5090` to require a specific model. On a shared host, run the command **inside your scheduler allocation**. If more than one GPU is visible, set `CUDA_VISIBLE_DEVICES` to one allocated GPU index or UUID. Only the explicit 4090 `--lock-clocks` option changes clocks. It requires root or non-interactive `sudo` for `nvidia-smi`.

| Goal | Option or command | Completion |
|---|---|---|
| Validate bundled files on CPU | `--check` | Exit 0 |
| Prepare weights, environment and native build | `--setup-only` | `PREPARED:` |
| Check decoded actions without timing | `--verify-only` | `PASS:` |
| Short comparison on either GPU | `--baselines all --smoke` | Task 0 only |
| Full comparison on either GPU | `--baselines all` | `summary.json` and `results.md` |
| Comparison and simulation | `--baselines all --libero` | Timing and per-policy episode counts |
| Run [LIBERO-10 trials](../../../docs/benchmark.md#3-closed-loop-success) | `--libero` | `COMPLETED:` and `full_suite=true` for 500 episodes |

Read the new `summary.json` printed at exit. Require exit status 0 and `"passed": true` for the fixed validation checks. On 4090, report timing-seed outliers separately from the fixed checks. A 5090 `WARNING` means that decoded actions exceeded tolerance.

Choose one command for your GPU. Add `--smoke` for a short run or `--libero` to include simulation. Use both for one episode on task 0 per evaluated policy.

```bash
python3 scripts/quickstart.py --gpu 4090 --baselines all
python3 scripts/quickstart.py --gpu 5090 --baselines all
```

The [4090 suite](../RTX-4090/baselines/README.md) checks, times and optionally simulates TensorRT, FlashRT and APXINF. The [5090 suite](../RTX-5090/README.md#compare-runtimes-and-profile-blocks) checks `5090_best` against BF16 Eager, times five runtimes and profiles three. Only `5090_best` runs in the simulator. Check the exit status even if timing reports exist.

## 2. Host and access

| Requirement | RTX 4090 | RTX 5090 |
|---|---|---|
| Host | Linux x86-64, Python 3.12 with `venv` and development headers, Git, Bash, GNU coreutils, C++17 | Same |
| GPU software | NVIDIA driver, `nvidia-smi`, CUDA Toolkit 12.x (tested with 12.4.131) | NVIDIA driver compatible with CUDA 13, `nvidia-smi`, CUDA Toolkit 13.0 (build tested with 13.0.88) |
| PyTorch | torch 2.9.0 and torchvision 0.24.0, cu128 wheels | Same wheels, native extensions built with CUDA 13.0 |
| Weights | [GR00T-N1.7-LIBERO](https://huggingface.co/nvidia/GR00T-N1.7-LIBERO) · `libero_10` only | [GR00T-N1.7-LIBERO](https://huggingface.co/nvidia/GR00T-N1.7-LIBERO) · `libero_10` |
| Extra tools for `--baselines all` | CUDA 12.8, GCC, curl, Rust and Cargo | CUDA 13.0 and CMake |
| Inputs | [20 bundled simulator frames](../RTX-4090/config/held_frames) and [two calibration tables](../RTX-4090/config/calibration) | Same frames and [LIBERO calibration](../RTX-5090/config/calibration_libero.json) |

Use `python3` version 3.9 or newer for the launcher. The managed environment uses `python3.12`. Provide `nvcc` on `PATH` or set `CUDA_HOME`. Allow space outside the checkout for CUDA wheels, model shards, caches, and reports. Online setup uses GitHub, PyPI, the PyTorch wheel index, and Hugging Face.

**Model access.** Accept the applicable terms on [Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B) and the selected checkpoint page. Use an existing Hugging Face login or provide `HF_TOKEN` through the host's secret manager. Keep credentials out of commands, logs, and tracked files. If a download is denied, use an authorized account or supply the local resources below.

## 3. What setup provides

The launcher creates a cached Python environment in `~/.cache/gr00t-libero`, installs the GPU-specific requirements, checks out [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T/tree/c56f54128d92f743889b7e4cecfc1ceafd88739e), and downloads pinned snapshots via the Hugging Face cache. `--cache PATH` changes the environment and run directory. Use `HF_HOME` to relocate the Hub cache. Every benchmark gets a fresh run directory.

| Component | Source and build |
|---|---|
| RTX 4090 | [Build script](../RTX-4090/scripts/build/build.sh) compiles `libgraph.so`. The [kernel loader](../RTX-4090/kernels/vision.py) compiles `vision`, `rotate`, `wide`, `ipref`, `lex` and `warm` into `work/build/`. |
| FlashAttention 2.8.3 | The launcher installs the [official CPython 3.12 wheel for CUDA 12 and torch 2.9](https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl) with a pinned digest. It supplies `flash_attn_2_cuda`. |
| RTX 5090 | The [build script](../RTX-5090/scripts/build.sh) builds 19 libraries, including `request_pack.so`, into `RTX-5090/src/engine/lib/`. The checkout must be writable. |
| System libraries | The driver supplies `libcuda.so`. Install the matching CUDA Toolkit including the runtime, development libraries, and headers. Driver stubs are for linking only. |

## 4. Offline and diagnostic runs

For a prepared machine, point the command at a Python 3.12 interpreter with the pinned dependencies, the pinned Isaac-GR00T Git checkout, a checkpoint directory containing `config.json` and both shards, and the Cosmos directory. Set the four path variables in the environment first.

```bash
python3 scripts/quickstart.py --offline \
  --python "$GROOT_PY" --isaac "$ISAAC" \
  --checkpoint "$CHECKPOINT" --cosmos "$COSMOS"
```

The 4090 numerical and simulation runs use the [Cosmos processor and tokenizer](../RTX-4090/config/cosmos.sha256). GR00T Official, CUDA Graph timing and the vendor benchmarks also need Cosmos backbone weights. The 5090 requires the full Cosmos snapshot. To reuse a completed online setup on the same machine, run `python3 scripts/quickstart.py --offline`.

For an offline 5090 comparison, reuse the same `--cache` after an online `--baselines all --setup-only`. Keep the pinned FlashRT and CUTLASS checkouts and the Isaac-GR00T TensorRT exporter. Add `--libero` to setup if simulation is needed.

For a CPU-only check of the bundled inputs and configuration, run `python3 scripts/quickstart.py --check`.

## 5. Read the results

**RTX 4090.** After [validation](../../../docs/correctness.md#2-vla), the launcher times PyTorch CUDA Graph and then `4090_best` on 20 fixed observations. Each implementation gets 2,000 end-to-end and 2,000 model measurements. See the [timing protocol](../RTX-4090/README.md#1-run-and-verify).

To measure [GR00T Official](results/4090/official.json) separately, run `python3 scripts/quickstart.py --gpu 4090 --baselines official`. It keeps the official CPU pipeline and GPU noise generation. Use `--tasks 0 --rounds 4` for a short timing check, or `--verify-only` for action checks alone. For a single closed-loop trial run `python3 scripts/quickstart.py --gpu 4090 --libero --policy eager --tasks 0 --episodes 1`.

For 2520 MHz timing, add `--lock-clocks` on a reserved GPU with permission to set and reset clocks, or `--strict-clocks` if the scheduler already locks the card. The default records observed clocks. The [published pair](results/4090/summary.json) measured 30.890 ms and 10.200 ms at 2520 MHz.

**RTX 5090.** The default command compares `5090_best` with PyTorch Eager (BF16). Open `results.md` for per-task latency and `summary.json` for the pooled median. Use `--verify-only` for [action checks](../../../docs/correctness.md#2-vla) without timing.

The [published 4.7207 ms](results/5090/summary.json) weights 149 and 155 tokens equally. Current runs use the GR00T-N1.7-LIBERO fine-tuned checkpoint and pool 2,000 calls per runtime. [Timing protocols](../../../docs/benchmark.md#1-vla) · [Frame checks](results/5090/action-checks.json)

Both paths measure wall time from CPU input to decoded CPU output at batch size 1. Weight loading, graph capture, and warmup are outside the timer. Speedup uses the baseline median divided by the optimized median for the same GPU and inputs. Use [separate simulations](../../../docs/benchmark.md#3-closed-loop-success) for task success.
