# RTX Blackwell (SM120) Megakernels (`sm120_rtx`)

Persistent NVFP4 decode and draft-verify megakernels for SM120 RTX Blackwell GPUs
(RTX 5090 and RTX PRO 6000 Blackwell Server Edition), integrated from upstream
**PEAR** (`mit-han-lab/pear`, Apache-2.0) and wired into RUAInfer's
`Qwen3_5DeployKernels` backend selector.

## Layout

- `gpu_backend.py`: vLLM GPU backend implementations for RTX 5090 (`FP8` KV) and RTX PRO 6000 (`BF16`/`FP8` KV)
- `nvfp4/common/csrc/`: Shared SM120 CUDA device helpers
- `nvfp4/rtx5090/`: SM120 RTX 5090 NVFP4 megakernel extension and launch wrappers
- `nvfp4/rtxpro6000/`: SM120 RTX PRO 6000 NVFP4 megakernel extension and launch wrappers
