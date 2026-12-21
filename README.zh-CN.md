# ![UltraFast Embodied](docs/assets/wordmark.svg)

<p align="center">
  <a href="README.md"><img src="docs/assets/nav/english.svg" alt="English"></a><a href="README.zh-CN.md" aria-current="page"><img src="docs/assets/nav/chinese-active.svg" alt="简体中文"></a>
  <a href="VLA/GR00T-N1.7/docs/overview.zh-CN.md"><img src="docs/assets/nav/vla.svg" alt="VLA"></a>
  <a href="RUA/Lento-1.0/docs/overview.zh-CN.md"><img src="docs/assets/nav/rua.svg" alt="RUA"></a>
  <a href="#2构建与运行"><img src="docs/assets/nav/build.zh-CN.svg" alt="构建与运行"></a>
  <a href="docs/README.md"><img src="docs/assets/nav/guide.zh-CN.svg" alt="Agent 指南"></a>
</p>

<p align="center">
  <a href="https://ultrafast-embodied.github.io/"><img src="docs/assets/project-page.svg" alt="访问 UltraFast Embodied 项目主页"></a>
  <a href="docs/quickstart.md"><img src="docs/assets/quickstart.svg" alt="快速开始"></a>
</p>

![GR00T N1.7 端到端时延（FlashRT → UltraFast）：RTX 4090 从 18.299 ms 降至 10.200 ms（1.79×），RTX 5090 从 11.6412 ms 降至 4.7207 ms（2.47×）。8 张 A800 上，Lento 1.0 平均动作间隔从官方 vLLM 的 1,594.5 ms 降至 778.1 ms（2.05×）。](docs/assets/speedup-overview.zh-CN.svg)

本仓库提供两套面向具身智能的高速推理框架。

- **[VLA](VLA/GR00T-N1.7/docs/overview.zh-CN.md)** 在单张 RTX 4090 或 RTX 5090 上运行 GR00T N1.7 视觉语言动作模型。模型根据相机图像、机器人状态和语言指令生成动作序列，使用 CUDA 和 Triton 算子加速推理。
- **[RUA](RUA/Lento-1.0/docs/overview.zh-CN.md)** 在 8 张 A800 80 GB 上运行 Lento 1.0 机器人智能体。规划器与观察器共享模型权重，通过推测解码、预填充优化和图像帧复用缩短动作间隔。

## 1、实验结果

### 1.1、VLA

#### GR00T N1.7

![VLA 相对 FlashRT 的端到端加速比在 RTX 4090 上为 1.79 倍，在 RTX 5090 上为 2.47 倍。](docs/assets/vla-speedup.zh-CN.svg)

单次请求输入两张 256 × 256 图像，去噪 4 步。端到端计时从 CPU 端输入开始，到 CPU 端收到解码后的动作结束。LIBERO-10 成功率来自单独的闭环评测，共 10 个任务，每个任务 50 回合。

| GPU 与运行时 | 端到端时延 (ms) | 模型时延 (ms) | 相对 FlashRT 的加速比 | LIBERO-10 成功率 |
|---|---:|---:|---:|---:|
| [RTX 4090 · 4090_best](VLA/GR00T-N1.7/RTX-4090/README.md) | [**10.200**](VLA/GR00T-N1.7/docs/results/4090/summary.json) | 10.120 | 1.79× | [448/500 (89.6%)](VLA/GR00T-N1.7/docs/results/4090/libero10.json) |
| [RTX 5090 · 5090_best](VLA/GR00T-N1.7/RTX-5090/README.md) | [**4.7207**](VLA/GR00T-N1.7/docs/results/5090/summary.json) | 4.6281 | 2.47× | [447/500 (89.4%)](VLA/GR00T-N1.7/docs/results/5090/libero10.json) |

RTX 4090 上，`4090_best` 的端到端时延为 **10.200 ms**，相对 [GR00T Official](VLA/GR00T-N1.7/docs/results/4090/official.json)（47.209 ms）加速 **4.63×**，相对 [PyTorch CUDA Graph](VLA/GR00T-N1.7/docs/results/4090/summary.json)（30.890 ms）加速 **3.03×**，相对 [FlashRT](VLA/GR00T-N1.7/docs/results/4090/baselines.json)（18.299 ms）加速 **1.79×**。

4090 在 2520 MHz 下取 20 份观测的时延中位数。5090 表中时延对 149 和 155 token 两档等权平均。两卡的 [Quick Start](docs/benchmark.md#1-vla) 均使用 GR00T-N1.7-LIBERO 微调权重，每种实现汇总 2,000 次调用取中位数。[基线与测试设置](VLA/GR00T-N1.7/docs/overview.zh-CN.md#2测试结果)

### 1.2、RUA

#### Lento 1.0

![在 8 张 A800 上，RUA 将平均动作间隔从 Lento 官方版（vLLM）的 1,594.5 ms 缩短至 778.1 ms，加速 2.05 倍。](docs/assets/rua-speedup.zh-CN.svg)

8 × A800 80 GB，BF16，TP8，双相机，异步 Observer。两组在 LIBERO-10 的每个任务上使用相同的 5 个初态，共 100 局。动作间隔含相机采集，不含动作执行。[计时口径](RUA/Lento-1.0/benchmarks/README.md#2-timing)

| 指标 | Lento 官方版（vLLM） | UltraFast（RUA） | 加速比 |
|---|---:|---:|---:|
| 平均动作间隔 | 1,594.5 ms | 778.1 ms | **2.05×** |

在仓库根目录执行 `bash RUA/Lento-1.0/scripts/run.sh --report`，仅需 Bash 和 Python 3 即可[离线复算](docs/benchmark.md#2-rua)。任务 0、种子 0 的三组配对记录采用 `step-v1`，每局取前五个有新规划请求的动作间隔，加速比为 **2.42×**。上表 **2.05×** 统计 100 局的全部动作间隔，保留了各任务的均值和间隔数。

## 2、构建与运行

Linux x86-64 · Python 3.12（含 `venv`）· Git · Bash · g++。首次运行自动安装依赖并编译算子。

| 项目 | GPU | CUDA 要求 | PyTorch | 模型与数据 |
|---|---|---|---|---|
| VLA | 1 × RTX 4090 | Toolkit 12.x（实测 12.4） | 2.9.0+cu128 | GR00T-N1.7-LIBERO |
| VLA | 1 × RTX 5090 | Toolkit 13.0 | 2.9.0+cu128 | GR00T-N1.7-LIBERO |
| RUA | 8 × A800 80 GB | 支持 CUDA 13 的驱动 | 2.13.0 | [Lento 1.0 等模型](RUA/Lento-1.0/docs/models.json)与 LIBERO 场景 |

在仓库根目录运行下方命令。首次使用请先[安装系统依赖](docs/environment.md)。

```bash
git clone https://github.com/ultrafast-embodied/ultrafast-embodied.git
cd ultrafast-embodied
```

### 2.1、VLA

[配置 GR00T 和 Cosmos-Reason2-2B 的访问权限](VLA/GR00T-N1.7/docs/quickstart.md#2-host-and-access)后，按显卡型号选择一条命令。多卡机器先用 `CUDA_VISIBLE_DEVICES` 选卡。

```bash
python3 VLA/GR00T-N1.7/scripts/quickstart.py --gpu 4090
python3 VLA/GR00T-N1.7/scripts/quickstart.py --gpu 5090
```

省略 `--gpu` 时自动识别唯一可见的 GPU。`--check` 检查本地文件，`--setup-only` 准备环境，`--verify-only` 校验数值。[默认流程](docs/quickstart.md#1-vla)还会测量时延并输出 `summary.json` 路径。

独占 4090 且具备锁频权限时，加 `--lock-clocks` 即可在 2520 MHz 下依次测 PyTorch CUDA Graph 和 `4090_best`。加 `--baselines official` 可单独测试官方默认推理流程。两种 GPU 默认使用同一组 20 份 LIBERO 观测。参见[5090 性能对照](VLA/GR00T-N1.7/RTX-5090/README.md)、[闭环成功率](docs/benchmark.md#3-closed-loop-success)和[4090 基线](docs/benchmark.md#4-external-baselines)。

复测 [4090 上的 TensorRT、FlashRT 和 APXINF](VLA/GR00T-N1.7/RTX-4090/baselines/README.md) 需要 CUDA 12.8，APXINF 另需 Rust 和 Cargo。[5090](VLA/GR00T-N1.7/RTX-5090/README.md#compare-runtimes-and-profile-blocks) 使用 CUDA 13.0 和 CMake，对比五种实现并对其中三种分模块计时。选择一条命令，去掉 `--libero` 可跳过闭环，加 `--smoke` 可短测任务 0。

```bash
python3 VLA/GR00T-N1.7/scripts/quickstart.py --gpu 4090 --baselines all --libero
python3 VLA/GR00T-N1.7/scripts/quickstart.py --gpu 5090 --baselines all --libero
```

### 2.2、RUA

首次运行前执行 `python3 scripts/prepare_data.py rua`，或设置 `VLA_MODELS` 和 `LIBERO_ASSETS` 指向[已有数据](docs/models.md#2-rua)。[环境配置](RUA/Lento-1.0/docs/QUICKSTART.md) · [算子编译](RUA/Lento-1.0/8x-A800-80GB/kernels/README.md)

```bash
bash RUA/Lento-1.0/scripts/run.sh --check        # 构建 35 个动态库并自检
TASK=0 SEED=0 bash RUA/Lento-1.0/scripts/run.sh --compare
```

要按归档设置实测三组对照，在 `--compare` 后加 `--repeat 3`。

`--check` 还会从空缓存编译并加载 FlashInfer TopK，不启动 GPU 推理。[单任务对照](docs/benchmark.md#2-rua)默认使用 `step-v1`，依次运行 vLLM 和 RUA。上表采用异步 Observer，覆盖全部任务。两局均通过校验后，结果写入 `RUA/Lento-1.0/runs/comparison-*/results.md`。

## 3、引用

引用 UltraFast Embodied 可使用下方 BibTeX。引用实验结果时，请同时注明源码版本、GPU 型号和模型权重。

```bibtex
@misc{ultrafastEmbodied2026,
  author = {{UltraFast Embodied contributors}},
  title  = {{UltraFast Embodied} --- {GR00T N1.7} and {Lento 1.0} inference on {LIBERO}},
  year   = {2026},
  url    = {https://github.com/ultrafast-embodied/ultrafast-embodied}
}
```

[VLA 相关项目与论文](VLA/GR00T-N1.7/docs/overview.zh-CN.md#32相关项目与论文)包括 Isaac-GR00T、Cosmos、NaiveRT 和 LIBERO。[RUA 相关项目与论文](RUA/Lento-1.0/docs/overview.zh-CN.md#3许可与引用)包括 Lento、RPent、RUAInfer、DFlash2、RLinf 和 vLLM。另有 [VLA](VLA/GR00T-N1.7/CITATION.cff) 和 [RUAInfer](RUA/Lento-1.0/runtime/RUAInfer/CITATION.cff) 的引用文件。

## 4、许可证

VLA 和 RUA 的自研代码统一采用 [Apache-2.0](LICENSE)。第三方代码、模型权重、数据集和仿真资源沿用各自的许可。详见 [NOTICE](NOTICE)、[GR00T 许可证](VLA/GR00T-N1.7/docs/overview.zh-CN.md#4许可证) 和 [Lento 许可证](RUA/Lento-1.0/docs/overview.zh-CN.md#3许可与引用)。

Built on NVIDIA Cosmos.
