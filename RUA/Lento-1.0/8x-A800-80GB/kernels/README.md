# SM80 kernels

## 1. Build and verify

From the repository root, run the following commands on a [configured host](../../README.md#2-quick-start).

```bash
bash RUA/Lento-1.0/scripts/setup.sh
bash RUA/Lento-1.0/scripts/build.sh --jobs 3
bash RUA/Lento-1.0/scripts/build.sh --check
```

Each build writes 35 shared libraries and their logs to a new directory under `.vla/builds/`. The build switches `.vla/current` only after checking hashes, loading every library and resolving the required x07 symbols. The last command repeats these checks without recompiling.

## 2. Libraries

| Source | Purpose | Output under `.vla/current/` |
| --- | --- | --- |
| [Decode](decode/source/) | BF16 layouts, DeltaNet, attention, MLP, eight-way tensor parallelism and vocabulary projection | `decode/decode.so` |
| [Prefill and Molmo](prefill/) | Tiled CUDA kernels and cuBLASLt calls for the Planner, Observer, preview and visual grounding | 31 libraries in `a800/` |
| [NaiveRT](other/naivert/) | Segmentation, mask processing and geometry | `cu13/kernels.so` |
| [UltraFast](other/ultrafast/) | Device-side speculative scheduling and Qwen attention | `ultra/driver.so` and `ultra/qwen_fa.so` |

The Planner and Observer use x07 for eight-row speculative verification. Single-row requests stay on the original runtime path. See [prefill dispatch](prefill/README.md) for the supported graph sizes.

The compiler fetches the pinned [FlashAttention and CUTLASS source archives](vendor/archives.json) into `.vla/cache/vendor/` (or reads pre-downloaded copies from `VLA_VENDOR_ARCHIVES`) and validates their SHA-256 checksums. The runtime checks `manifest.json` and `x07.json` against the current build.
