# RUA · Lento 1.0 快速配置

从仓库根目录运行下方的 Bash 代码块，完成环境配置、构建所有 Kernel 和 CPU 自检。遇到首个错误就停止，报告失败步骤和缺少的依赖。不要修改系统驱动、覆盖共享环境或启动 GPU 推理。回复时隐藏用户名、绝对路径和凭据。

## 1、准备主机与数据

目标平台为 Linux x86_64、Python 3.12、支持 CUDA 13 的 NVIDIA 驱动。完整任务使用 8 张 A800 80 GB。主机需提供 `nvidia-smi`、`libcuda.so.1`、可用的 EGL、Bash、Git、GNU coreutils、flock、tar、curl、ffmpeg、g++ 和 Python venv。Ubuntu 24.04 的[系统依赖安装命令](../../../docs/environment.md)可在主机准备阶段执行。

首次使用可执行 `python3 scripts/prepare_data.py rua --plan` 查看下载清单，去掉 `--plan` 即可准备模型和场景。脚本默认写入 `~/.cache/lento-ultrafast/`，配置时自动识别。[已有数据或离线校验](../../../docs/models.md#2-rua)可直接使用以下目录。

| 环境变量 | 目录内容 |
| --- | --- |
| `VLA_MODELS` | `Lento-1.0/`、`Qwen3.8-27B-DFlash2/`、`Molmo2-8B/`、`siglip2-base-patch16-224/` 和 `FastSAM-x.pt`。版本与大小见[模型清单](models.json)，安装脚本会读取这份文件。 |
| `LIBERO_ASSETS` | 指向 LIBERO 的 `libero/libero/assets/`，其中应有 `stable_hope_objects/`、`stable_scanned_objects/`、`turbosquid_objects/`。 |

默认从 `RUA/Lento-1.0/` 向上查找依赖根目录，并尝试复用已有的 `.venv/`、`.venv-rpent/` 和 `vendor/pkgs/` 中的仿真依赖。可用 `VLA_HOST` 指定依赖根目录，用 `VLA_SIM_PACKAGES` 指定包含 `common/`、`core/`、`muj/`、`ray/`、`scheduler/`、`sim/` 的目录。未找到完整环境时，在 `.vla/deps/` 按[锁文件](../scripts/locks/)安装。若要使用 `RUA/Lento-1.0/` 下的隔离环境，执行前在同一个 Bash 会话中设置 `VLA_FRESH=1`。可用 `VLA_PYTHON` 指定 Python 3.12 可执行文件。

## 2、一键配置、构建与自检

`setup.sh` 检查模型与场景并配置依赖，`build.sh` 编译动态库，`run.sh --check` 验证库加载、仿真初始状态和运行时接口。下方命令在自检后结束。[单回合评测](../../../docs/quickstart.md#2-rua)和[计时口径](../../../docs/benchmark.md#2-rua)见根目录指南。

```bash
(
  set -euo pipefail
  umask 077
  cd RUA/Lento-1.0
  test -f scripts/setup.sh && test -f docs/models.json || {
    echo '请检查仓库中的 RUA/Lento-1.0 目录' >&2
    exit 2
  }
  args=()
  if [[ "${VLA_FRESH:-0}" == 1 ]]; then
    args+=(--fresh)
  fi
  if [[ -n "${VLA_WHEELHOUSE:-}" ]]; then
    args+=(--wheelhouse "$VLA_WHEELHOUSE")
  fi
  cuda_pkgs="${VLA_CUDA_WHEELS:-$PWD/../../../packages/linux-x86_64}"
  if [[ -d "$cuda_pkgs" ]]; then
    (
      cd "$cuda_pkgs"
      sha256sum --check - <<'SHA256'
7f82250d7782aa23b6cfe765ecc7db554bd3c2870c43f3d1821f1d18aebf0548  nvidia_cuda_runtime-13.0.96-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
37936a16db8fe4ac1f065c2139360608a543a09275cb1a1af612e08cfa065436  nvidia_cublas-13.1.1.3-py3-none-manylinux_2_27_x86_64.whl
SHA256
    )
    py="$(command -v python3 || command -v python3.12)"
    wheel_uri="$("$py" -c 'import pathlib, sys; print(pathlib.Path(sys.argv[1]).resolve().as_uri())' "$cuda_pkgs")"
    export PIP_FIND_LINKS="$wheel_uri${PIP_FIND_LINKS:+ $PIP_FIND_LINKS}"
  elif [[ -n "${VLA_CUDA_WHEELS:-}" ]]; then
    echo 'VLA_CUDA_WHEELS 指定的目录不存在' >&2
    exit 2
  fi
  bash scripts/setup.sh "${args[@]}"
  bash scripts/build.sh --jobs "${BUILD_JOBS:-2}"
  bash scripts/run.sh --check
)
```

成功时应在 `RUA/Lento-1.0/` 下生成 `.vla/config.sh` 和 `.vla/current/manifest.json`，构建并检查 35 个动态库，包括 1 个 x07 Decode、31 个 A800 算子库和 3 个运行时库。`--check` 还会在空的临时目录中编译并加载 vLLM 使用的 FlashInfer `topk.so`，不启动模型服务或推理。核对[四条成功提示](../../../docs/correctness.md#1-before-inference)和退出码 0 后，自检即完成。

## 3、外部动态库

`setup.sh` 在 `.vla/link/` 创建指向 `libcudart.so.13` 的 `libcudart.so`，并测试 C++ 链接。脚本通过 `LIBRARY_PATH` 和 `LD_LIBRARY_PATH` 分别配置编译和加载路径，无需修改系统 CUDA 或 Python 包。若出现 `cannot find -lcudart`，重新运行上方配置与自检命令。其他问题见[环境排障](../../../docs/environment.md#3-recovery)。

以下是自研动态库直接依赖的两份 NVIDIA 官方 Linux x86_64 包。点击包名可下载含 `.so` 的原始 wheel。把两个文件放在与仓库同级的 `packages/linux-x86_64/`（相对 `RUA/Lento-1.0/` 为 `../../../packages/linux-x86_64/`） 或通过 `VLA_CUDA_WHEELS` 指定的可信目录，上面的代码会先校验 SHA-256，再让 pip 使用该目录。没有本地包时，在线安装按锁文件获取相同版本。

| 官方 wheel | 提供的动态库 |
| --- | --- |
| [nvidia-cuda-runtime==13.0.96](https://files.pythonhosted.org/packages/2e/24/d1558f3b68b1d26e706813b1d10aa1d785e4698c425af8db8edc3dced472/nvidia_cuda_runtime-13.0.96-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl) | `libcudart.so.13` |
| [nvidia-cublas==13.1.1.3](https://files.pythonhosted.org/packages/3b/cd/154ca20c38269e05eff77c1464e6c1da89f50a6390b565e9d82e06bc11e1/nvidia_cublas-13.1.1.3-py3-none-manylinux_2_27_x86_64.whl) | `libcublasLt.so.13` |

CUDA 编译器、其余 Python 和 CUDA 依赖由锁文件规定。FlashAttention 与 CUTLASS 源码归档的版本及 SHA-256 校验值固定在 `8x-A800-80GB/kernels/vendor/archives.json`，编译时自动下载并校验到 `.vla/cache/vendor/`（离线模式可通过 `VLA_VENDOR_ARCHIVES` 指定预下载目录）。已有完整工具链时可用 `VLA_CUDA_HOME` 指定含 `bin/nvcc`、`lib/libcudadevrt.a` 和上述两个动态库的 CUDA 根目录。

若要完全离线安装，需将 `VLA_WHEELHOUSE` 指向覆盖所有锁文件的完整 wheel 目录（并将 `8x-A800-80GB/kernels/vendor/archives.json` 所列的 CUTLASS 和 FlashAttention 源码归档一并放入该目录，或单独用 `VLA_VENDOR_ARCHIVES` 指定），并用 `NONO_BIN` 指定 nono 0.82.0 的 Linux x86_64 musl 可执行文件。仅有上述两个 wheel 不能完成离线安装。在线模式无需配置这些变量，缺少 nono 或源码归档时 `setup.sh`（以及 `build.sh`）会自动下载并校验 SHA-256。
