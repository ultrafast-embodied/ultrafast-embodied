# RUA · Lento 1.0

[仓库首页](../../../README.zh-CN.md) · [English](../README.md)

面向 8 张 NVIDIA A800 80 GB 的 [Lento 1.0](https://arxiv.org/abs/2612.18627) 推理优化。项目整合了 UltraFast 运行时和自研 CUDA 算子，加速 LIBERO-10 任务中的推测解码、预填充和视觉感知。

[运行时](../runtime/) · [Decode](../8x-A800-80GB/kernels/decode/source/) · [Prefill](../8x-A800-80GB/kernels/prefill/) · [全部算子](../8x-A800-80GB/kernels/) · [评测](../benchmarks/)

## 1、性能

8 × A800 80 GB，BF16，TP8，双相机，异步 Observer。两组在 LIBERO-10 的每个任务上使用相同的 5 个初态，共 100 局。动作间隔含相机采集，不含动作执行。[计时口径](../benchmarks/README.md#2-timing)

| 指标 | Lento 官方版（vLLM） | Ultrafast（RUA） | 加速比 |
|---|---:|---:|---:|
| 平均动作间隔 | 1,594.5 ms | 778.1 ms | **2.05×** |

## 2、快速开始

在仓库根目录[配置主机](../../../docs/environment.md)并执行 `python3 scripts/prepare_data.py rua`，或设置 `VLA_MODELS` 和 `LIBERO_ASSETS` 指向[已有数据](../../../docs/models.md#2-rua)。

```bash
bash RUA/Lento-1.0/scripts/run.sh --check
TASK=0 SEED=0 bash RUA/Lento-1.0/scripts/run.sh --compare
```

`--check` 编译并检查 35 个动态库和 FlashInfer TopK，不启动推理。[单任务对照](../../../docs/benchmark.md#2-rua)默认用 `step-v1` 依次运行 vLLM 和 RUA。两局均通过校验后，结果写入模型目录下的 `runs/comparison-*/results.md`。上表采用异步 Observer，覆盖全部任务。

[环境配置](QUICKSTART.md) · [编译说明](../8x-A800-80GB/kernels/README.md)

## 3、许可与引用

自研代码采用 [Apache-2.0](../../../LICENSE)。第三方组件保留原有许可证和署名，详见 [NOTICE](../../../NOTICE)。

<details>
<summary>各组件许可与署名</summary>

| 许可证 | 组件 |
| --- | --- |
| Apache-2.0 | [RPent](../runtime/RPent/LICENSE)、[RUAInfer](../runtime/RUAInfer/LICENSE) ([NOTICE](../runtime/RUAInfer/NOTICE))、[RLinf](../benchmarks/vendor/RLinf/LICENSE)、[vLLM](https://github.com/vllm-project/vllm/blob/main/LICENSE) |
| MIT | [LIBERO 代码](../benchmarks/vendor/LIBERO/LICENSE)、[Flash Linear Attention](https://github.com/fla-org/flash-linear-attention/blob/main/LICENSE)（[随附许可](../licenses/Flash-Linear-Attention.txt)） |
| CC BY 4.0 | [LIBERO 数据集](../benchmarks/vendor/LIBERO/README.md#license) |
| BSD-3-Clause | [FlashAttention](https://github.com/Dao-AILab/flash-attention/blob/main/LICENSE)、[CUTLASS](https://github.com/NVIDIA/cutlass/blob/main/LICENSE.txt) |

[Prefill](../8x-A800-80GB/kernels/prefill/gdn.py) 和 [Decode](../runtime/RUAInfer/ruainfer/models/ultrafast/gdn_decode.py) 文件头保留了来源说明；FlashAttention 与 CUTLASS 源码版本及校验值固定在 [archives.json](../8x-A800-80GB/kernels/vendor/archives.json)，构建时自动下载并校验。模型权重、仿真场景和 NVIDIA 运行库分别适用发布方的条款。

</details>

<details>
<summary>BibTeX 与上游项目</summary>

引用实验结果时，请注明源码版本。

```bibtex
@misc{ultrafastEmbodiedRua2026,
  author = {{UltraFast Embodied contributors}},
  title  = {{UltraFast Embodied} --- {Lento 1.0} inference on eight {NVIDIA A800} GPUs},
  year   = {2026},
  url    = {https://github.com/ultrafast-embodied/ultrafast-embodied}
}
```

[Lento 1.0](https://arxiv.org/abs/2612.18627) · [RPent / Harness VLA](https://arxiv.org/abs/2607.08448) · [RUAInfer](../runtime/RUAInfer/CITATION.cff) · [DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) · [LIBERO](https://arxiv.org/abs/2306.03310) · [RLinf](../benchmarks/vendor/RLinf/README.md#citation-and-acknowledgement) · [vLLM](https://arxiv.org/abs/2309.06180)

</details>
