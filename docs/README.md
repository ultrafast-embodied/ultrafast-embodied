# Agent guide

Run the commands in Bash from the [repository root](../README.md#2-build-and-run). Use the extracted source or the `main` branch. Record the source version before running an experiment.

| Goal | Start here |
|---|---|
| Check the host or prepare dependencies | [Environment](environment.md) |
| Locate weights, simulation assets or offline inputs | [Models and data](models.md) |
| Build and test TensorRT, FlashRT and APXINF on 4090 | [Short and full runs](../VLA/GR00T-N1.7/RTX-4090/baselines/README.md) |
| Run GR00T or compare all baselines on one RTX 4090 or 5090 | [Common VLA commands](quickstart.md#1-vla) |
| Check RUA setup and FlashInfer compilation without inference | [Environment](environment.md#2-rua) → [Expected output](correctness.md#1-before-inference) |
| Run Lento on eight A800 GPUs | [RUA quick start](quickstart.md#2-rua) |
| Check files, a build or a completed run | [Correctness](correctness.md) |
| Reproduce timings or compare with the README | [Benchmarks](benchmark.md) |

For a fresh checkout, follow **Environment → Models and data → Quick start → Correctness → Benchmarks**. Use one path per allocation. For setup only, stop at VLA `--setup-only` or RUA `setup.sh`.

| README claim | Local experiment | Additional inputs |
|---|---|---|
| 4090 latency and success | Fixed-frame benchmark and a separate 500-episode run | [Native baselines](benchmark.md#4-external-baselines) build from pinned sources with CUDA 12.8 and Rust |
| 5090 latency and success | Use `--baselines all` for [five-way timing](benchmark.md#1-vla) or `--libero` for 500 episodes. | The launcher downloads the GR00T-N1.7-LIBERO fine-tuned checkpoint. |
| A800 action gaps | [All-task results](benchmark.md#2-rua) use the asynchronous Observer. The local `--compare` check runs one task with `step-v1`. | [Five models and LIBERO](models.md#2-rua) |

Report the command, commit, GPU, inputs, exit status and output location. On failure, identify the failing step and keep its logs. Use only results from the requested run. Redact credentials and private paths before sharing.
