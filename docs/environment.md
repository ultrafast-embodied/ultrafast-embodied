# Environment

Start at the repository root on Linux x86-64. Check the host against the [requirements table](../README.md#2-build-and-run).

On Ubuntu 24.04, install missing host packages once. On a managed host, use the administrator's installation. The GPU driver and NVIDIA EGL libraries must be available on the host.

```bash
sudo apt-get update
sudo apt-get install -y bash git ca-certificates curl wget tar unzip coreutils util-linux \
  python3.12 python3.12-dev python3.12-venv python3-pip build-essential pkg-config \
  cmake ninja-build ffmpeg libseccomp2 libegl1 libgl1 libglx0 libglib2.0-0t64
```

Check the Python interpreter and driver before downloading models.

```bash
python3.12 --version
nvidia-smi --query-gpu=name,driver_version --format=csv
```

## 1. VLA

Use CUDA Toolkit 12.x for RTX 4090 or 13.0 for RTX 5090. If the toolkit is missing, configure the [NVIDIA package repository](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html) first. Install only the toolkit for your GPU.

```bash
cuda_version=12.8  # RTX 4090, including vendor baselines. Set 13.0 for RTX 5090.
sudo apt-get install -y "cuda-toolkit-${cuda_version/./-}"
export CUDA_HOME="/usr/local/cuda-$cuda_version"
export PATH="$CUDA_HOME/bin:$PATH"
```

For APXINF only, use [Rust and Cargo](https://rustup.rs/) (tested with 1.96.0). With rustup installed, run `rustup toolchain install 1.96.0` and `export RUSTUP_TOOLCHAIN=1.96.0`. Check the selected CUDA compiler and bundled files.

```bash
nvcc --version
python3 VLA/GR00T-N1.7/scripts/quickstart.py --check
```

`--check` reads bundled files on CPU. Select one allocated GPU and prepare the matching environment without model inference. Change `4090` to `5090` for Blackwell.

```bash
python3 VLA/GR00T-N1.7/scripts/quickstart.py --gpu 4090 --setup-only
```

This probes CUDA, installs [dependencies](../VLA/GR00T-N1.7/docs/quickstart.md#3-what-setup-provides), fetches [weights](models.md#1-vla) and builds the native runtime. Expect `PREPARED:`. The 4090 compiles additional kernels on first inference. Add `--libero` for simulation dependencies and fine-tuned weights. Subsequent runs reuse downloads and rebuild run-specific artifacts.

| Resource | Planning estimate or requirement |
|---|---|
| Disk | Budget 40 GB for 4090 or 60 GB for 5090, plus simulator assets. Check free space on the cache and build volumes. |
| [4090 vendor baselines](../VLA/GR00T-N1.7/RTX-4090/baselines/README.md) | CUDA 12.8, GCC, curl and 65 GB free. APXINF needs Rust and Cargo. Use `--baselines all --setup-only --libero` to build engines, run FlashRT calibration and prepare the simulator. |
| [5090 comparison](../VLA/GR00T-N1.7/RTX-5090/README.md#compare-runtimes-and-profile-blocks) | CUDA 13.0 and CMake. `--baselines all --setup-only` prepares the comparison environment, the optimized libraries and FlashRT. TensorRT exports and builds engines during measurement. |
| Tools | Python 3.12 headers, `venv`, C++17, Git, Bash and GNU coreutils |
| Paths | `--cache` outside Git for environments and runs, `HF_HOME` for snapshots. 5090 builds in the checkout. |
| Simulation | NVIDIA EGL and OpenGL libraries. Set `MUJOCO_EGL_DEVICE_ID` if the EGL device order differs. |

## 2. RUA

[Prepare models and assets](models.md#2-rua). Allow at least 96 GB for model files alone, plus space for LIBERO, wheels, environments, builds and logs. The host needs a CUDA 13 driver, FFmpeg, EGL, libseccomp2 and the [system tools](../RUA/Lento-1.0/docs/QUICKSTART.md#1准备主机与数据). The pinned Python packages include the CUDA 13 toolchain. For setup only, run the first command. On a configured host you can run `--check` directly.

```bash
bash RUA/Lento-1.0/scripts/setup.sh
bash RUA/Lento-1.0/scripts/run.sh --check
```

Setup validates the inputs, reuses compatible environments or installs [pinned dependencies](../RUA/Lento-1.0/scripts/locks/) and writes `RUA/Lento-1.0/.vla/config.sh`. It links `.vla/link/libcudart.so` to the selected CUDA 13 runtime and checks `-lcudart -lcuda` with the host C++ compiler. `--check` builds missing libraries and [tests FlashInfer and the runtime](correctness.md#1-before-inference) without GPU inference.

To reuse an existing environment, set `VLA_HOST` to the directory containing `.venv/`, `.venv-rpent/` and `vendor/pkgs/`. Override the last path with `VLA_SIM_PACKAGES` if needed. It must contain `common/`, `core/`, `muj/`, `ray/`, `scheduler/` and `sim/`. Set [model and asset paths](models.md#2-rua) before setup.

For a clean install, use a new checkout and pass `--fresh` to `setup.sh`. Set `VLA_PYTHON` if Python 3.12 is outside `PATH`. Before installing, check that your [package index](#3-recovery) serves the pinned wheels. For [offline setup](../RUA/Lento-1.0/docs/QUICKSTART.md#3外部动态库), place the wheels and the two source archives listed in `RUA/Lento-1.0/8x-A800-80GB/kernels/vendor/archives.json` in `--wheelhouse` (or point `VLA_VENDOR_ARCHIVES` to them) and set `NONO_BIN`.

Only full episodes require free ports 8080, 26793, 28320 and 29324. The runner creates a private media directory in writable `/dev/shm` and removes it on exit.

## 3. Recovery

| Symptom | Action |
|---|---|
| GitHub authentication unavailable on the host | Transfer a source archive to the host, extract it and run commands from the extracted directory. Keep credentials off the host. |
| Package mirror returns HTTP 403 | If permitted, run `PIP_INDEX_URL=https://pypi.org/simple bash RUA/Lento-1.0/scripts/setup.sh --fresh` or supply an offline wheelhouse. |
| Model download denied | Check access to the pinned repositories and supply credentials via the environment. |
| RUA linker cannot find `-lcudart` | Rerun `bash RUA/Lento-1.0/scripts/setup.sh` and `bash RUA/Lento-1.0/scripts/run.sh --check`. The scripts expose `.vla/link` through `LIBRARY_PATH` for linking and `LD_LIBRARY_PATH` for loading. Leave the system toolkit and wheel files unchanged. |
| Missing CUDA library or compiler | Check the driver and selected toolkit. For RUA, rerun `setup.sh` with the matching wheelhouse or `VLA_CUDA_HOME`. |
| RUA checkout moved or model paths changed | Rerun `bash RUA/Lento-1.0/scripts/setup.sh` and `bash RUA/Lento-1.0/scripts/build.sh`. |
| GPU busy or EGL unavailable | Use an allocated idle GPU and verify the NVIDIA EGL installation. RUA accepts `--wait` for busy GPUs. |
