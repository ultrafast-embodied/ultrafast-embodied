# UltraFast runtime

The Planner and Observer share model weights across eight GPUs. The runtime reuses camera frames, computes multimodal RoPE positions on the GPU and overlaps visual encoding with post-action text processing.

## 1. Request flow

| Stage | Implementation |
| --- | --- |
| Start the service | [launcher.py](engine/launcher.py) verifies the x07 source and library, then records the eight-row verification graphs for both roles. [server.py](engine/server.py) warms up prefill and Molmo. |
| Capture observations | [RPent](RPent/rpent/stateless/) runs the planning loop and asynchronous observer. [The LIBERO controller](RPent/robots/libero/lento/) reuses poses until the environment advances. |
| Reuse frames | [gap_cache.py](engine/gap_cache.py) checks camera frame references shared by planning, observation and grounding. |
| Prepare inputs | [shared.py](engine/shared.py) starts post-action vision work early. [gap_rope.py](engine/gap_rope.py) builds rotary positions on the GPU. |
| Serve requests | [RUAInfer](RUAInfer/ruainfer/models/ultrafast/) manages CUDA graphs, caches, DFlash2 verification and inference for Qwen and Molmo. |

## 2. Run

From the repository root, run `bash RUA/Lento-1.0/scripts/run.sh` for one episode or `bash RUA/Lento-1.0/scripts/run.sh --check` for build and interface checks. The launcher loads the [CUDA libraries](../8x-A800-80GB/kernels/) built in this checkout. See the [benchmark guide](../benchmarks/) for output files and timing.
