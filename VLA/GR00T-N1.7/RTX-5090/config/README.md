# RTX 5090 calibration

[calibration_libero.json](calibration_libero.json) contains 240 FP8 activation scales and two Cross-KV global scales for [LIBERO-10](https://huggingface.co/nvidia/GR00T-N1.7-LIBERO/tree/658540327860f93dd2cb9c1ed3e3b10fb792a0eb/libero_10). The runtime loads it at initialization. FlashRT prepares its own scales. TensorRT uses the official unquantized pipeline.

## How the scales are measured

1. Read [libero_demo](https://github.com/NVIDIA/Isaac-GR00T/tree/c56f54128d92f743889b7e4cecfc1ceafd88739e/demo_data/libero_demo) from the pinned Isaac-GR00T checkout. Sample 32 evenly spaced observations from each of episodes 0, 1 and 2. Each observation contains two RGB views, robot state and the episode instruction. Use one seeded CPU FP32 noise tensor of shape `[1,40,132]` rounded to BF16 per observation. The benchmark uses separate recorded observations.
2. Load the matching checkpoint and the LIBERO processor. Round parameters through FP16 and run the reference model in FP32 with TF32 disabled and math attention. For every linear layer under `backbone` (excluding the language output head) or `action_head.vl_self_attention`, record the maximum absolute input over each request.
3. For each layer, take the 99.9th percentile of its 96 maxima using linear interpolation. Store `max(percentile / 448, 1e-8)` as its FP8 activation scale.
4. Run the first calibration request through the quantized path with provisional scales. Measure the BF16 features feeding Cross-KV, separately for non-image tokens (key `0`) and image tokens (key `2`). Freeze `max(absmax / 448, 1e-12)` for each group. Local NVFP4 activation scales are still computed at runtime.

## Maintainer utility

From `RTX-5090/`, run `python scripts/export_calibration.py statistics.json table.json` to package an existing offline calibration record. The input must contain `samples`, `sample_amax`, `activation_scales`, `cross_globals` and `cross_reference.sample.id`. The utility checks the layer names, recomputes the FP8 scales, and carries over the two measured Cross-KV scales. The runtime reads the resulting scale file during initialization.
