# Hopper (SM90a) CUDA Kernels (`sm90_hopper`)

Self-contained JIT-compiled CUDA extension and vLLM `0.28.0` worker extension
for NVIDIA H100/H800/H200 (`sm_90a`) Qwen3.8-27B serving.

## Contents

- `csrc/hopper_qwen38_ops.cu`:
  - `gdn_decode_post_conv_mtp_kernel` & `gdn_decode_post_conv_mtp_splitv_kernel` (`cp.async.ca`, `grid_v=4`, solves TP=8 `HV/H=3` GDN decode bottleneck)
  - `ar_oneshot_gemma_rmsnorm_kernel` (MNNVL one-shot AllReduce + GemmaRMSNorm)
  - `fused_qk_rmsnorm_mrope_gate_kernel` (fused Q/K RMSNorm + MRoPE + gate)
  - `fused_dual_gemma_rmsnorm_cat_kernel` (MTP pre-FC dual GemmaRMSNorm + concat)
  - `fused_dflash2_grouped_conv_kernel` (opt-in DFlash2 grouped causal conv)
- `cuda_extension.py`: zero-external-dep JIT compiler (`load_hopper_ops`, `ensure_cuda_toolkit_on_env`)
- `worker_extension.py`: `HopperQwen38WorkerExtension` for `--worker-extension-cls`

## Worker Hook Environment Flags

| Variable | Default | Description |
| --- | --- | --- |
| `VLLM_H100_FUSED_GDN_MTP` | `1` | Enable fused GDN post-conv MTP kernel |
| `VLLM_H100_GDN_SPLITV` | `0` | Enable split-V GDN decode kernel (`HV/H=3` TP=8) |
| `VLLM_H100_GDN_SPLITV_MAX_BLOCKS` | `96` | Max split-V blocks |
| `VLLM_H100_CACHE_GEMMA_NORM` | `1` | Cache FP32 GemmaRMSNorm weight view |
| `VLLM_H100_BF16_GEMMA_NORM_FUSION` | `0` | Enable BF16 MNNVL AR+Norm fusion (FP8 path) |
| `VLLM_H100_FUSED_QK_MROPE_GATE` | `0` | Enable fused QK RMSNorm + MRoPE + gate |
| `VLLM_H100_FUSED_MTP_PRE_FC` | `0` | Enable fused dual GemmaRMSNorm + concat |
| `VLLM_H100_FUSED_DFLASH2_CONV` | `0` | Enable fused DFlash2 grouped conv |
