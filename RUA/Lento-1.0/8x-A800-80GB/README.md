# Lento 1.0 · 8 × A800 80 GB

[Model and results](../README.md) · [Kernel sources](kernels/README.md) · [Runtime](../runtime/README.md) · [Evaluation](../benchmarks/README.md)

| Component | Configuration |
|---|---|
| Hardware | Eight A800 80 GB GPUs, SM80, eight-way tensor parallelism |
| [Toolchain](../scripts/locks/requirements-a800.lock) | CUDA 13.0, PyTorch 2.13.0, vLLM 0.28.0 |
| [Runtime preset](../runtime/RUAInfer/configs/lento/a800_8gpu.yaml) | Shared planner and observer, DFlash2 speculative decoding |
| [Native libraries](kernels/README.md#2-libraries) | One x07 decoder, 31 prefill and perception libraries, three runtime libraries |

Set the [model and asset paths](../README.md#2-quick-start) and run from the repository root.

```bash
bash RUA/Lento-1.0/scripts/run.sh --check
TASK=0 SEED=0 bash RUA/Lento-1.0/scripts/run.sh
```

The [builder](../scripts/compile_kernels.py) reads `8x-A800-80GB/kernels/` and verifies all 35 libraries before activating the build under `.vla/current/`. The [episode launcher](../scripts/run.sh) writes each run to a separate directory under `runs/`.
