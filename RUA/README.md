# RUA · Robot-use agents

[Repository overview](../README.md) · [Lento 1.0](Lento-1.0/README.md) · [Runtime](Lento-1.0/runtime/README.md) · [Benchmarks](Lento-1.0/benchmarks/README.md) · [Agent guide](../docs/README.md)

## 1. Performance

8 × A800 80 GB, BF16, TP8, two cameras and an asynchronous Observer. LIBERO-10, 10 tasks × 5 matched starts per system (100 episodes total). Action gaps include camera capture and exclude motion. [Timing details](Lento-1.0/benchmarks/README.md#2-timing)

| Metric | Lento Official (vLLM) | Ultrafast (RUA) | Speedup |
|---|---:|---:|---:|
| Mean action gap | 1,594.5 ms | 778.1 ms | **2.05×** |

## 2. Quick start

| Resource | Requirement |
|---|---|
| GPUs | [8 × A800 80 GB](Lento-1.0/8x-A800-80GB/README.md) |
| NVIDIA driver | CUDA 13 support |
| Host | Linux x86-64, Python 3.12 with `venv`, Git, Bash, g++, FFmpeg, EGL and libseccomp2 |
| `VLA_MODELS` | Absolute path to the [model directory](Lento-1.0/docs/models.json) |
| `LIBERO_ASSETS` | Absolute path to `libero/libero/assets` in the LIBERO checkout |

From the repository root, [install system packages](../docs/environment.md) and run `python3 scripts/prepare_data.py rua` once or point both variables to [existing data](../docs/models.md#2-rua).

```bash
bash RUA/Lento-1.0/scripts/run.sh --check
TASK=0 SEED=0 bash RUA/Lento-1.0/scripts/run.sh --compare
```

`--check` builds and verifies 35 libraries and FlashInfer TopK without inference. The [single-task check](../docs/quickstart.md#2-rua) runs vLLM then RUA with `step-v1`. It writes `runs/comparison-*/results.md` under the model directory after both episodes pass. The table above uses asynchronous sampling across all tasks.

[Setup guide](Lento-1.0/docs/QUICKSTART.md) · [Build instructions](Lento-1.0/8x-A800-80GB/kernels/README.md) · [License](../LICENSE) · [Notices](../NOTICE) · [Component licenses and citation](Lento-1.0/README.md#3-license-and-citation)
