# Datacenter Blackwell (SM103a) Megakernels & Four-Six Quantization (`sm103_blackwell`)

Self-contained persistent decode/speculative megakernels and Four-Six adaptive
NVFP4 (`M=4` vs `M=6` per-block MSE selection) + static FP8 quantization helpers
for NVIDIA Blackwell (`sm_103a` B300/B200) and RTX Blackwell (`sm_120` RTX 5090 /
RTX PRO 6000).

## Upstream Attribution

- **Blackwell Megakernels**: The SM103a/SM120 persistent decode and draft-verify megakernels (`blackwell/`, `../sm120_rtx/`, `deploy_kernels.py`, `worker_extension.py`) are directly integrated and adapted from **MIT HAN Lab's [PEAR](https://github.com/mit-han-lab/pear)** (`pear/models/qwen3_5/deploy/`, Apache-2.0, [arXiv:2611.18562](https://arxiv.org/abs/2611.18562)).
- **Speculative Drafting & Quantization**: Block-diffusion drafting uses upstream **DFlash / DFlash2**, and NVFP4 mixed-precision block scaling follows upstream **Four-Six**.
- **RUAInfer's Contribution**: Packaging these upstream Blackwell kernels and quantization utilities behind RUAInfer's hardware validation, multi-role `VllmEngineBackend`, and single-GPU 3-service CUDA MPS co-location stack (`ruainfer/orchestrator/mps.py`).

## Layout

- `blackwell/nvfp4/`: SM103a NVFP4+FP8 persistent decode megakernel + fused DFlash2 draft kernel (`csrc/`, `draft/`, `extension.py`, `runner.py`, `schedule.py`, `step.py`)
- `blackwell/bf16/`: SM103a BF16 persistent decode megakernel + fused DFlash2 draft kernel
- `blackwell/common/`: Shared SM103a FlashInfer GDN / MRoPE / logprobs / step helpers
- Sibling `../sm120_rtx/nvfp4/`: SM120 RTX 5090 & RTX PRO 6000 NVFP4 megakernels
- `deploy_kernels.py`, `worker_extension.py`, `memory_plan.py`, `cuda_extension.py`: vLLM `0.28.0` worker extension (`DeployWorkerExtension`) and JIT extension builder
- `foursix_quant.py`: Pure-PyTorch (lazy-imported) Four-Six NVFP4 (`group_size=16`) & static FP8 quantization helpers + ModelOpt 0.48 `MIXED_PRECISION` config builder

## Activation

Set `RUAINFER_BLACKWELL_KERNELS=ruainfer.engines.kernels.sm103_blackwell.deploy_kernels.Qwen3_5DeployKernels`
and pass `--worker-extension-cls ruainfer.engines.kernels.sm103_blackwell.worker_extension.DeployWorkerExtension`
to vLLM (`max_num_seqs=1`, `tp=1`, non-eager, DFlash2 enabled).
