# GR00T N1.7 · LIBERO

[仓库首页](../../../README.zh-CN.md) · [English](../README.md) · [快速开始](quickstart.md) · [RTX 4090](../RTX-4090/README.md) · [RTX 5090](../RTX-5090/README.md)

面向 GR00T N1.7 的单卡推理实现，使用混合精度 CUDA 和 Triton 算子。

## 1、快速开始

在已分配单张 GPU 的 Linux 主机上，按[环境与模型访问说明](quickstart.md#2-host-and-access)准备好工具链和权限，在 `VLA/GR00T-N1.7/` 目录下按显卡选择一条命令。省略 `--gpu` 可自动识别唯一可见的 GPU。

```bash
python3 scripts/quickstart.py --gpu 4090
python3 scripts/quickstart.py --gpu 5090
```

脚本会准备环境、编译算子、检查数值正确性并测量时延。可用 `--setup-only` 单独配置环境，`--verify-only` 单独验算。独占 4090 且具备锁频权限时，加 `--lock-clocks` 可在 2520 MHz 下依次测 PyTorch CUDA Graph 和 `4090_best`。加 `--baselines official` 可单独测试 GR00T Official。[离线运行](quickstart.md) · [闭环评测](../../../docs/benchmark.md#3-closed-loop-success)

两卡均可加 `--baselines all`。4090 使用 CUDA 12.8、Rust 和 Cargo [复测 TensorRT、FlashRT 和 APXINF](../RTX-4090/baselines/README.md)。5090 使用 CUDA 13.0 和 CMake [对比五种实现并分模块计时](../RTX-5090/README.md#compare-runtimes-and-profile-blocks)。追加 `--smoke` 短测任务 0，追加 `--libero` 运行闭环。

按运行结束时给出的路径打开 `summary.json`，查看[正确性检查](../../../docs/correctness.md#2-vla)和[时延指标](../../../docs/benchmark.md#1-vla)。

## 2、测试结果

批大小 1，双路 256 × 256 RGB 图像，去噪 4 步。端到端计时从 CPU 端输入开始，到 CPU 端收到解码后的动作结束。LIBERO-10 闭环测试共 10 个任务，每个任务 50 回合。横线表示未报告结果。

### 2.1、RTX 4090

[GR00T-N1.7-LIBERO](https://huggingface.co/nvidia/GR00T-N1.7-LIBERO)，锁频 2520 MHz，20 帧固定观测，每种实现计时 2,000 次，时延取中位数。

- `4090_best` 相对 [GR00T Official](results/4090/official.json) 加速 **4.63×**，相对 [PyTorch CUDA Graph](results/4090/summary.json) 加速 **3.03×**，相对 FlashRT 加速 **1.79×**。
- GR00T Official 直接调用官方推理接口，推理时在 GPU 上生成噪声。PyTorch CUDA Graph 将主干和 4 步去噪录入同一张图，噪声预先生成。官方版只报告时延。
- LIBERO-10 闭环每回合最多执行 520 步，[四个基线](results/4090/baselines.json)最多执行 720 步。

| 运行时 | 端到端时延 (ms) | 模型时延 (ms) | LIBERO-10 成功率 |
|---|---:|---:|---:|
| GR00T Official | 47.209 | 44.900 | — |
| PyTorch CUDA Graph | 30.890 | 29.036 | 447/500 (89.4%) |
| TensorRT | 22.811 | 21.039 | 447/500 (89.4%) |
| FlashRT | 18.299 | 16.424 | 446/500 (89.2%) |
| APXINF | 23.014 | 20.640 | 455/500 (91.0%) |
| **[4090_best](../RTX-4090/README.md)** | **10.200** | **10.120** | [448/500 (89.6%)](results/4090/libero10.json) |

表中保留原始结果。使用随仓库提供的校准帧[完整复测](results/4090/baseline-replay.json)时，FlashRT 成功 445/500 回合，另两条基线的成功数不变。

### 2.2、RTX 5090

[表中时延](results/5090/summary.json)对 149 和 155 token 两档等权平均。GPU 未锁频，CPU 单线程。[当前脚本](../../../docs/benchmark.md#1-vla)使用 GR00T-N1.7-LIBERO 微调权重，汇总 10 个任务的调用取中位数。[动作数值校验](results/5090/action-checks.json)通过 15/20 帧，闭环成功率单独统计。

| 运行时 | 端到端时延 (ms) | GPU 模型时延 (ms) | LIBERO-10 成功率 |
|---|---:|---:|---:|
| PyTorch Eager | 125.4972 | 123.0708 | — |
| PyTorch CUDA Graph | 27.6729 | 24.2404 | — |
| TensorRT Optimized | 23.7355 | 19.1566 | — |
| FlashRT NVFP4 | 11.6412 | 7.8968 | — |
| **[5090_best](../RTX-5090/README.md)** | **4.7207** | **4.6281** | **[447/500 (89.4%)](../docs/results/5090/libero10.json)** |

## 3、引用

### 3.1、如何引用本项目

可使用 [CITATION.cff](../CITATION.cff) 或下方的 BibTeX。引用测试结果时请注明提交号、GPU 和模型权重。

```bibtex
@misc{ultrafastEmbodiedVla2026,
  author = {{UltraFast Embodied contributors}},
  title  = {{UltraFast Embodied} --- {GR00T N1.7} inference on {RTX 4090} and {RTX 5090}},
  year   = {2026},
  url    = {https://github.com/ultrafast-embodied/ultrafast-embodied}
}
```

### 3.2、相关项目与论文

- **模型**采用 [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) 的参考实现和处理器，架构与主干见 [GR00T N1 论文](https://arxiv.org/abs/2503.14734)和 [Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B)。
- **推理**使用 [PyTorch](https://github.com/pytorch/pytorch) 和 [Triton](https://github.com/triton-lang/triton)。4090 版使用 [FlashAttention-2](https://github.com/Dao-AILab/flash-attention)（[论文](https://arxiv.org/abs/2307.08691)），5090 版包含来自 [NaiveRT](https://github.com/NaiveAI-Labs/NaiveRT) 的代码。
- **评测**使用 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)（[论文](https://arxiv.org/abs/2306.03310)）的仿真任务，4090 版数值检查使用 [Ultrafast-Bench](https://github.com/ultrafast-bench/ultrafast-bench)。

## 4、许可证

自研代码采用 [Apache-2.0](../../../LICENSE)，模型权重适用 [NVIDIA Open Model License](../licenses/NVIDIA-Open-Model.txt)。第三方组件署名及再分发条款见 [NOTICE](../../../NOTICE) 和 [licenses/](../licenses/)。

Built on NVIDIA Cosmos
