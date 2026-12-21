# GR00T N1.7 on RTX 5090

[Setup](../docs/quickstart.md) · [Runtime](src/engine/runtime.py) · [Kernels](kernels) · [Calibration](config/README.md) · [Results](../docs/results/5090/summary.json)

`5090_best` runs `LIBERO_PANDA` with [GR00T-N1.7-LIBERO](https://huggingface.co/nvidia/GR00T-N1.7-LIBERO/tree/main/libero_10). It uses FP8 for the vision and language backbones and NVFP4 for the main DiT projections. CUDA Graphs cover preprocessing, model execution, four denoising steps and action decoding. Two streams overlap independent work. DiT attention and FFN use programmatic dependent launch.

## Quick start

Run from `VLA/GR00T-N1.7` with one visible RTX 5090, CUDA Toolkit 13.0, Python 3.12 and [model access](../docs/quickstart.md#2-host-and-access).

```bash
python3 scripts/quickstart.py --gpu 5090
```

This command builds `5090_best`, checks its decoded actions against PyTorch Eager (BF16) and times both runtimes. Each request starts with CPU inputs and ends when the decoded actions return to the CPU.

The benchmark alternates between two [recorded observations](../RTX-4090/config/held_frames/) per task, each with a fixed noise seed. It runs 20 warmups and 200 timed calls per task. Open `results.md` in the printed run directory for per-task P50 and P95 latency and the median across all 2,000 timed calls per runtime.

| Goal | Command |
|---|---|
| Build without inference | `python3 scripts/quickstart.py --gpu 5090 --setup-only` |
| Check all 20 observations without timing | `python3 scripts/quickstart.py --gpu 5090 --verify-only` |
| Evaluate 10 tasks × 50 initial states | `python3 scripts/quickstart.py --gpu 5090 --libero` |
| Check one simulator episode | `python3 scripts/quickstart.py --gpu 5090 --libero --tasks 0 --episodes 1` |

**Closed-loop evaluation.** `5090_best` completed [447 of 500 LIBERO-10 episodes (89.4%)](../docs/results/5090/libero10.json). The simulator executes eight actions per query and allows up to 520 steps per episode.

## Compare runtimes and profile blocks

Install CMake and allow space for CUDA dependencies, model weights, ONNX export and TensorRT engines. The [comparison script](../scripts/_suite_5090.py) fetches the pinned FlashRT and CUTLASS sources and builds the extensions.

Start with task 0 to check all five runtimes and the three block profiles.

```bash
python3 scripts/quickstart.py --gpu 5090 --baselines all --smoke
```

For all 10 tasks, run the same command without `--smoke`.

```bash
python3 scripts/quickstart.py --gpu 5090 --baselines all
```

Append `--libero` for 500 episodes with `5090_best`, or `--smoke --libero` for one episode on task 0. With `--baselines all --libero`, `--tasks` and `--episodes` select simulator cases only. The timing suite covers all tasks unless `--smoke` is set.

The original `_suite_5090.py` entry remains available. It includes simulation by default, uses one episode per task with `--smoke` and accepts `--skip-libero` to skip simulation.

| Backend | Execution |
|---|---|
| PyTorch Eager | Isaac-GR00T BF16 policy |
| PyTorch CUDA Graph | BF16 model replay with CPU preprocessing and decoding |
| TensorRT Optimized | Official unquantized full pipeline with an action-head CUDA Graph |
| FlashRT NVFP4 | FP8 backbone, full 24-layer ViT, main merger and NVFP4 action head |
| `5090_best` | GPU preprocessing, FP8 backbone, NVFP4 DiT and GPU decoding |

[TensorRT](tests/trt_adapter.py) uses the [Isaac-GR00T exporter](https://github.com/NVIDIA/Isaac-GR00T/tree/c56f54128d92f743889b7e4cecfc1ceafd88739e/scripts/deployment/trt) at `c56f541`. Task 0 supplies the preferred sequence length of 149 tokens. One set of eight dynamic engines covers all seven observed lengths from 145 to 156 tokens. Each task captures its own action-head CUDA Graph. The benchmark checks that each task uses the captured graph.

Open `results.md` for the combined report.

| Report | Contents |
|---|---|
| `verify/summary.json` | Per-observation errors for `5090_best` against PyTorch Eager |
| `benchmark/results.md` | End-to-end and GPU model latency for all five runtimes, measured in separate runs |
| `profile/results.md` | Block timings for PyTorch CUDA Graph, FlashRT NVFP4 and `5090_best` |

The [published 4.7207 ms](../docs/results/5090/summary.json) gives equal weight to 149 and 155 tokens. The [current comparison](tests/compare.py) uses the GR00T-N1.7-LIBERO fine-tuned checkpoint and takes the median of 2,000 calls across 10 tasks. [Timing protocols](../../../docs/benchmark.md#1-vla)

The [archived action check](../docs/results/5090/action-checks.json) passed 15/20 frames. The `--baselines all` suite saves reports and exits nonzero if any frame fails. The 447/500 simulator score is a separate metric.

## Runtime API

Create one runtime per instruction. Supply two 256 × 256 RGB views (`uint8`), robot state and CPU BF16 noise of shape `[1, 40, 132]`. Each call returns seven fields of shape `[1, 16, 1]`. The example uses the same inputs as the benchmark.

```python
import os
from bench import task_cases
from engine import Runtime

prompt, cases, _, _ = task_cases(0)
runtime = Runtime(os.environ["GR00T_CHECKPOINT"], (256, 256), prompt)
try:
    for observation, noise in cases:
        actions = runtime.infer(observation, noise)
finally:
    runtime.close()
```

## Manual build

Run all commands from `VLA/GR00T-N1.7/` in the same shell. Use Linux x86-64, Python 3.12, C++17, CUDA Toolkit 13.0, and a compatible driver. The build was verified with nvcc 13.0.88. Set `CUDA_HOME` or make sure the matching `nvcc` is on your `PATH`.

```bash
target=RTX-5090
python3.12 -m venv "$target/.venv"
source "$target/.venv/bin/activate"
export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r "$target/config/requirements.txt"
bash "$target/scripts/build.sh"
```

The [Python dependencies](config/requirements.txt) use the cu128 build of PyTorch. The native extensions compile with CUDA 13 and require the Python development headers. The build writes 19 SM120 and SM120a libraries to `RTX-5090/src/engine/lib/`. On a build machine without a GPU, you can link against the CUDA driver stub library. At runtime, load the actual CUDA driver.

Set `ISAAC` to the [pinned source checkout](https://github.com/NVIDIA/Isaac-GR00T/tree/c56f54128d92f743889b7e4cecfc1ceafd88739e), `GR00T_CHECKPOINT` to the `libero_10` directory and `GR00T_COSMOS_PATH` to the Cosmos-Reason2-2B snapshot. Use the [model guide](../../../docs/models.md#1-vla) for local paths.

```bash
export PYTHONPATH="$PWD/RTX-5090/src:$PWD/RTX-5090/tests:$ISAAC"
python RTX-5090/tests/bench.py --task 0
```
