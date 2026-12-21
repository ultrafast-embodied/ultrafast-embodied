# RTX 4090 · TensorRT, FlashRT and APXINF

Run from the repository root on one reserved RTX 4090. The default [quick start](../README.md) times PyTorch CUDA Graph and `4090_best`. Use `python3 VLA/GR00T-N1.7/scripts/quickstart.py --gpu 4090 --baselines official` to measure [GR00T Official](../tests/official.py) without building vendor engines. Here `--baselines all` selects the three vendor engines below.

## 1. Prepare the host

| Resource | Requirement |
|---|---|
| System | Linux x86-64, Python 3.12 with headers and venv, Git, Bash, curl, GCC/G++ (tested with 11.4), GNU coreutils |
| GPU | RTX 4090, CUDA Toolkit 12.8 with headers and nvcc, NVIDIA EGL for LIBERO |
| Storage | Allow 65 GB free for a cold build, downloads and temporary exports. Keep `--cache` outside Git. |
| Models | [Access and revisions](../../../../docs/models.md#1-vla) for GR00T-N1.7-LIBERO and Cosmos-Reason2-2B, including the backbone |
| APXINF | Rust and Cargo on PATH (tested with 1.96.0), access to crates.io on first build |

Select one device with `CUDA_VISIBLE_DEVICES`. Set `CUDA_HOME` to the toolkit root. Log in to Hugging Face or append `--checkpoint /path/to/libero_10 --cosmos /path/to/Cosmos-Reason2-2B`. Both paths must contain `config.json`. Setup fetches [pinned sources](sources.py), installs PyTorch 2.9.0+cu128 and [runtime dependencies](prepare.py), then builds locally.

## 2. Run

For the same short command on either GPU, use `--baselines all --smoke`. On 4090 this selects task 0 and ten calls per frame. Append `--libero` for one episode per runtime.

```bash
python3 VLA/GR00T-N1.7/scripts/quickstart.py --gpu 4090 --baselines all --smoke
```

To select a different task and sample count, this example uses two held frames, four calls per frame and one live episode per runtime.

```bash
python3 VLA/GR00T-N1.7/scripts/quickstart.py --gpu 4090 --baselines all --libero --tasks 2 --episodes 1 --rounds 4
```

Run the full comparison on an exclusive GPU with clock permissions.

```bash
python3 VLA/GR00T-N1.7/scripts/quickstart.py --gpu 4090 --baselines all --lock-clocks --libero
```

| Option | Effect |
|---|---|
| `--baselines tensorrt`, `flashrt` or `apxinf` | Build and run only the selected backend. |
| `--check` | Verify bundled files on CPU, including [80 calibration frames](../config/calibration/baselines/manifest.json). |
| `--setup-only --libero` | Prepare the selected runtimes and simulator. FlashRT runs GR00T to generate calibration features. |
| `--offline` | Reuse the same prepared cache, model paths and toolchain. |
| `--verify-only` | Compare decoded actions without timing or simulation. Exits nonzero on any numerical failure. |
| `--libero` | Add 10 × 50 simulator episodes after timing. Omit for actions and timing alone. |
| `--lock-clocks` | Set 2520 MHz during measurements and reset on exit. Requires root or non-interactive sudo for nvidia-smi. Use `--strict-clocks` for an existing lock. Omit both to observe only. |
| `--resume /path/to/run` | Repeat the original command with this option. Checks and timings run again. Completed episode records are reused. |

## 3. Interpret the output

The printed run directory contains `results.md` and `summary.json`. See `probes/` for action errors and sensitivity to both cameras and noise. `reports/suite-speed/` contains timings and clock samples. `reports/episodes/` contains live outcomes, initial states and seeds.

- **Actions.** Compare 16 × 7 decoded actions with fresh BF16 GR00T predictions at seeds 80504–80523. [Existing limits](../tests/limits.json) apply per frame. Timing and rollout runs report outliers in `action_failures`. A completed benchmark can have numerical failures.
- **Latency.** Pool 2,000 calls per scope across 20 frames after 10 warmups each. End-to-end spans CPU observations to decoded CPU actions. Model timing covers staged graph execution through device synchronization.
- **Success.** Use 500 episodes per runtime, up to 720 steps each, with eight actions per request. Seed = 2601 + 100 × task + initial state. Partial runs are diagnostics.

In the [prior full replay](../../docs/results/4090/baseline-replay.json), relative L2 exceeded 5% on 3 of 20 frames each for FlashRT and APXINF. The short check includes one such FlashRT frame (task 2, query 8). Report this even if the simulator succeeds.

[Original results](../../docs/results/4090/baselines.json) and [full replay](../../docs/results/4090/baseline-replay.json) are separate. Two reconstructed calibration frames differ from the originals. FlashRT uses one of them among its 40 selected frames. Its replay scored 445/500 versus 446/500 originally. All 20 timing frames are unchanged.

## 4. What gets built

| Backend | Local work |
|---|---|
| [TensorRT](tensorrt/build.sh) | Export NVIDIA's full pipeline, build eight plans with TensorRT 10.15.1.29 and an indexed LLM plan, check graph parity. |
| [FlashRT](flashrt/build.sh) | Compile SM89 kernels and attention with CUTLASS 4.4.2, derive calibration features and capture the full graph. |
| [APXINF](apxinf/build.sh) | Compile the upstream Rust/CUDA extension and a graph timing probe. |

No prebuilt engine or private environment is required. To reduce build parallelism, set `MAX_JOBS=2`. Use a new cache after changing the GPU driver, toolkit or pinned sources.
