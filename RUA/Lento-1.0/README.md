# RUA · Lento 1.0

[RUA](../README.md) · [8 × A800](8x-A800-80GB/README.md) · [中文说明](docs/overview.zh-CN.md)

Run [Lento 1.0](https://arxiv.org/abs/2612.18627) on eight NVIDIA A800 80 GB GPUs. The RUA implementation combines the UltraFast runtime with custom CUDA kernels for speculative decoding, prefill and perception.

[Runtime](runtime/) · [Decode](8x-A800-80GB/kernels/decode/source/) · [Prefill](8x-A800-80GB/kernels/prefill/) · [All kernels](8x-A800-80GB/kernels/) · [Benchmarks](benchmarks/)

## 1. Performance

8 × A800 80 GB, BF16, TP8, two cameras and an asynchronous Observer. LIBERO-10, 10 tasks × 5 matched starts per system (100 episodes total). Action gaps include camera capture and exclude motion. [Timing details](benchmarks/README.md#2-timing)

| Metric | Lento Official (vLLM) | Ultrafast (RUA) | Speedup |
|---|---:|---:|---:|
| Mean action gap | 1,594.5 ms | 778.1 ms | **2.05×** |

## 2. Quick start

| Resource | Requirement |
|---|---|
| GPU | 8 × NVIDIA A800 80 GB |
| Host | Linux x86-64, Python 3.12 with `venv`, Git, Bash, g++, FFmpeg, EGL and libseccomp2 |
| NVIDIA driver | CUDA 13 support |
| [Pinned runtime](scripts/locks/requirements-a800.lock) | PyTorch 2.13.0, vLLM 0.28.0, nvcc 13.0.88, CUDA runtime 13.0.96 |
| `VLA_MODELS` | Absolute path to the directory containing [all five models](docs/models.json) |
| `LIBERO_ASSETS` | Absolute path to `libero/libero/assets` in the LIBERO checkout |

From the repository root, [install system packages](../../docs/environment.md) and run `python3 scripts/prepare_data.py rua` once or point both variables to [existing data](../../docs/models.md#2-rua).

```bash
bash RUA/Lento-1.0/scripts/run.sh --check
TASK=0 SEED=0 bash RUA/Lento-1.0/scripts/run.sh --compare
```

`--check` builds and verifies 35 libraries and FlashInfer TopK without inference. The [single-task check](../../docs/quickstart.md#2-rua) runs vLLM then RUA with `step-v1`. It writes `runs/comparison-*/results.md` under the model directory after both episodes pass. The table above uses asynchronous sampling across all tasks.

[Setup guide](docs/QUICKSTART.md) · [Kernel build](8x-A800-80GB/kernels/README.md)

## 3. License and citation

Original code is licensed under [Apache-2.0](../../LICENSE). Third-party components retain their own licenses and credits. See [NOTICE](../../NOTICE).

<details>
<summary>Component licenses and credits</summary>

| License | Component |
| --- | --- |
| Apache-2.0 | [RPent](runtime/RPent/LICENSE), [RUAInfer](runtime/RUAInfer/LICENSE) ([NOTICE](runtime/RUAInfer/NOTICE)), [RLinf](benchmarks/vendor/RLinf/LICENSE), [vLLM](https://github.com/vllm-project/vllm/blob/main/LICENSE) |
| MIT | [LIBERO code](benchmarks/vendor/LIBERO/LICENSE), [Flash Linear Attention](https://github.com/fla-org/flash-linear-attention/blob/main/LICENSE) ([bundled notice](licenses/Flash-Linear-Attention.txt)) |
| CC BY 4.0 | [LIBERO datasets](benchmarks/vendor/LIBERO/README.md#license) |
| BSD-3-Clause | [FlashAttention](https://github.com/Dao-AILab/flash-attention/blob/main/LICENSE), [CUTLASS](https://github.com/NVIDIA/cutlass/blob/main/LICENSE.txt) |

See the [prefill](8x-A800-80GB/kernels/prefill/gdn.py) and [decode](runtime/RUAInfer/ruainfer/models/ultrafast/gdn_decode.py) headers for attribution, and [archives.json](8x-A800-80GB/kernels/vendor/archives.json) for the pinned FlashAttention and CUTLASS source archives fetched at build time. Model weights, simulation assets and NVIDIA libraries have separate terms.

</details>

<details>
<summary>BibTeX and upstream projects</summary>

Include the source version when reporting results.

```bibtex
@misc{ultrafastEmbodiedRua2026,
  author = {{UltraFast Embodied contributors}},
  title  = {{UltraFast Embodied} --- {Lento 1.0} inference on eight {NVIDIA A800} GPUs},
  year   = {2026},
  url    = {https://github.com/ultrafast-embodied/ultrafast-embodied}
}
```

[Lento 1.0](https://arxiv.org/abs/2612.18627) · [RPent / Harness VLA](https://arxiv.org/abs/2607.08448) · [RUAInfer](runtime/RUAInfer/CITATION.cff) · [DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) · [LIBERO](https://arxiv.org/abs/2306.03310) · [RLinf](benchmarks/vendor/RLinf/README.md#citation-and-acknowledgement) · [vLLM](https://arxiv.org/abs/2309.06180)

</details>
