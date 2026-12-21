#!/usr/bin/env python3
# Copyright 2026 The RUAInfer Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Standalone Four-Six MIXED_PRECISION (NVFP4 + FP8) PTQ exporter for Qwen3.8-27B.

Produces checkpoints compatible with both native vLLM ``modelopt_mixed`` and
RUAInfer SM103a Blackwell NVFP4 persistent megakernels.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from pathlib import Path
from typing import Any

from ruainfer.engines.kernels.sm103_blackwell.foursix_quant import (
    E2M1_MAX,
    E4M3_MAX,
    build_modelopt_mixed_quant_config,
    build_qwen38_quant_layer_spec,
    quantize_fp8_static,
    quantize_nvfp4_foursix,
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "python",
            "description": "Submit one Python cell.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
                "additionalProperties": False,
            },
        },
    }
]


def _make_synthetic_pair() -> tuple[Any, Any]:
    from PIL import Image, ImageDraw

    imgs = []
    for bg, shapes in (
        (
            (215, 210, 200),
            [
                ((60, 120, 200, 260), (40, 40, 40)),
                ((260, 150, 420, 310), (240, 240, 235)),
            ],
        ),
        (
            (190, 200, 210),
            [
                ((120, 100, 360, 340), (180, 50, 50)),
                ((300, 260, 460, 440), (40, 150, 70)),
            ],
        ),
    ):
        im = Image.new("RGB", (512, 512), color=bg)
        dr = ImageDraw.Draw(im)
        for box, col in shapes:
            dr.ellipse(box, fill=col)
        imgs.append(im)
    return imgs[0], imgs[1]


def build_calibration_samples(
    processor: Any,
    images_dir: Path | None,
) -> list[dict[str, Any]]:
    """Build multimodal dual-camera + Python tool + text calibration samples."""
    from PIL import Image, ImageEnhance, ImageOps

    if (
        images_dir is not None
        and (images_dir / "agentview.png").is_file()
        and (images_dir / "wrist.png").is_file()
    ):
        img_agent = Image.open(images_dir / "agentview.png").convert("RGB")
        img_wrist = Image.open(images_dir / "wrist.png").convert("RGB")
    else:
        img_agent, img_wrist = _make_synthetic_pair()

    w, h = img_agent.size
    image_pairs = [
        (img_agent, img_wrist),
        (
            img_agent.crop(
                (int(w * 0.08), int(h * 0.08), int(w * 0.92), int(h * 0.92))
            ).resize((w, h)),
            ImageEnhance.Brightness(img_wrist).enhance(1.25),
        ),
        (ImageEnhance.Brightness(img_agent).enhance(0.75), ImageOps.mirror(img_wrist)),
        (
            ImageEnhance.Contrast(img_agent).enhance(1.35),
            img_wrist.rotate(15, expand=False),
        ),
    ]
    sys_prompt = (
        "You are an embodied manipulation planner controlling a robot arm "
        "from dual camera views (agentview and wrist camera). Use the `python` "
        "tool to ground targets, segment objects, and execute motion primitives."
    )

    conversations: list[tuple[list[dict[str, Any]], list[Any], bool, bool]] = [
        (
            [
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Locate the bowl and drawer handle."},
                        {"type": "image"},
                        {"type": "image"},
                    ],
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "python",
                                "arguments": {
                                    "code": (
                                        "pt = grounder.ground(obs.agentview, 'bowl')\n"
                                        "seg = segmenter.perceive(obs.id, frames)\n"
                                        "print(pt, len(seg.masks))"
                                    )
                                },
                            },
                        }
                    ],
                },
            ],
            list(image_pairs[0]),
            True,
            False,
        ),
        (
            [
                {"role": "user", "content": "Reply with exactly OK."},
                {"role": "assistant", "content": "OK"},
            ],
            [],
            False,
            False,
        ),
    ]

    batches: list[dict[str, Any]] = []
    for msgs, imgs, use_tools, think in conversations:
        rendered = processor.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=think,
            tools=TOOLS if use_tools else None,
        )
        batch = processor(
            text=[rendered],
            images=imgs if imgs else None,
            return_tensors="pt",
        )
        batches.append(dict(batch))
    return batches


def calibrate_input_scales(
    src_dir: Path,
    images_dir: Path | None,
    layer_spec: dict[str, str],
    siblings: list[tuple[str, ...]],
) -> tuple[dict[str, float], dict[str, Any]]:
    """Collect per-layer activation amax and unify across fused siblings."""
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    t0 = time.monotonic()
    processor = AutoProcessor.from_pretrained(str(src_dir))
    samples = build_calibration_samples(processor, images_dir)
    total_tokens = sum(int(b["input_ids"].numel()) for b in samples)

    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(src_dir), dtype=torch.bfloat16
    ).to("cuda:0")
    model.eval()
    named_modules = dict(model.named_modules())
    amax_map = {
        name: torch.zeros((), dtype=torch.float32, device="cuda:0")
        for name in layer_spec
    }
    hooks = []
    for name in layer_spec:

        def _make_hook(layer_name: str, target_map: dict[str, Any]):
            def _pre_hook(_mod: Any, inputs: tuple[Any, ...]) -> None:
                x = inputs[0]
                if x is not None and x.numel() > 0:
                    target_map[layer_name] = torch.maximum(
                        target_map[layer_name], x.detach().abs().max().float()
                    )

            return _pre_hook

        hooks.append(
            named_modules[name].register_forward_pre_hook(_make_hook(name, amax_map))
        )

    with torch.inference_mode():
        for batch in samples:
            gpu_batch = {
                k: (v.to("cuda:0") if isinstance(v, torch.Tensor) else v)
                for k, v in batch.items()
            }
            model(**gpu_batch, use_cache=False)

    for h in hooks:
        h.remove()

    raw_amax = {k: float(v.item()) for k, v in amax_map.items()}
    unified_amax = dict(raw_amax)
    for grp in siblings:
        g_max = max(raw_amax[n] for n in grp)
        for n in grp:
            unified_amax[n] = g_max

    input_scales = {
        name: max(
            unified_amax[name]
            / ((E2M1_MAX * E4M3_MAX) if algo == "NVFP4" else E4M3_MAX),
            1e-12,
        )
        for name, algo in layer_spec.items()
    }
    stats = {
        "num_samples": len(samples),
        "total_tokens": total_tokens,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    del model, amax_map, samples
    gc.collect()
    torch.cuda.empty_cache()
    return input_scales, stats


def export_checkpoint(src_dir: Path, dst_dir: Path, images_dir: Path | None) -> None:
    """Export a Qwen3.8-27B BF16 checkpoint to Four-Six MIXED_PRECISION NVFP4+FP8."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    t_total = time.monotonic()
    dst_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((src_dir / "config.json").read_text())
    num_layers = int(cfg["text_config"]["num_hidden_layers"])
    layer_spec, siblings = build_qwen38_quant_layer_spec(num_layers)
    input_scales, calib_stats = calibrate_input_scales(
        src_dir, images_dir, layer_spec, siblings
    )

    src_index = json.loads((src_dir / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def load_src(k: str) -> torch.Tensor:
        with safe_open(str(src_dir / src_index[k]), framework="pt", device="cpu") as sf:
            return sf.get_tensor(k)

    shared_w_amax: dict[str, float] = {}
    for grp in siblings:
        g_amax = max(float(load_src(f"{n}.weight").abs().max().item()) for n in grp)
        for n in grp:
            shared_w_amax[n] = g_amax

    pending: dict[str, torch.Tensor] = {}
    pending_bytes = 0
    shard_max_bytes = 4_800_000_000
    temp_shards: list[tuple[Path, list[str]]] = []
    total_bytes = 0
    nvfp4_errors: dict[str, float] = {}
    fp8_errors: dict[str, float] = {}

    def flush_shard() -> None:
        nonlocal pending, pending_bytes, total_bytes
        if not pending:
            return
        idx = len(temp_shards) + 1
        tmp_path = dst_dir / f".tmp_shard_{idx:05d}.safetensors"
        save_file(pending, str(tmp_path), metadata={"format": "pt"})
        temp_shards.append((tmp_path, list(pending.keys())))
        total_bytes += tmp_path.stat().st_size
        pending = {}
        pending_bytes = 0

    def add_tensor(name: str, tensor: torch.Tensor) -> None:
        nonlocal pending_bytes
        tc = tensor.contiguous()
        nbytes = tc.numel() * tc.element_size()
        if pending and pending_bytes + nbytes > shard_max_bytes:
            flush_shard()
        pending[name] = tc
        pending_bytes += nbytes

    for key in sorted(src_index):
        if key.startswith("mtp."):
            continue
        layer_name = key[: -len(".weight")] if key.endswith(".weight") else None
        algo = layer_spec.get(layer_name) if layer_name is not None else None
        if algo is not None and layer_name is not None:
            w_gpu = load_src(key).to("cuda:0")
            w_amax = shared_w_amax.get(layer_name, float(w_gpu.abs().max().item()))
            in_scale = torch.tensor(input_scales[layer_name], dtype=torch.float32)
            if algo == "NVFP4":
                ws2 = torch.tensor(
                    max(w_amax / (E2M1_MAX * E4M3_MAX), 1e-12), dtype=torch.float32
                )
                w_q, w_s, ws2_cpu, rel_err, _ = quantize_nvfp4_foursix(
                    w_gpu, ws2, block_size=16
                )
                nvfp4_errors[layer_name] = rel_err
                add_tensor(f"{layer_name}.weight", w_q)
                add_tensor(f"{layer_name}.weight_scale", w_s)
                add_tensor(f"{layer_name}.weight_scale_2", ws2_cpu)
                add_tensor(f"{layer_name}.input_scale", in_scale)
            else:
                ws = torch.tensor(max(w_amax / E4M3_MAX, 1e-12), dtype=torch.float32)
                w_fp8, ws_cpu, rel_err = quantize_fp8_static(w_gpu, ws)
                fp8_errors[layer_name] = rel_err
                add_tensor(f"{layer_name}.weight", w_fp8)
                add_tensor(f"{layer_name}.weight_scale", ws_cpu)
                add_tensor(f"{layer_name}.input_scale", in_scale)
            del w_gpu
        else:
            add_tensor(key, load_src(key))

    flush_shard()
    torch.cuda.empty_cache()

    n_shards = len(temp_shards)
    weight_map: dict[str, str] = {}
    for idx, (tmp_p, keys) in enumerate(temp_shards, start=1):
        fname = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
        tmp_p.rename(dst_dir / fname)
        for k in keys:
            weight_map[k] = fname

    (dst_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {"metadata": {"total_size": total_bytes}, "weight_map": weight_map},
            indent=2,
        )
        + "\n"
    )
    config_quant, hf_quant = build_modelopt_mixed_quant_config(num_layers)
    cfg["quantization_config"] = config_quant
    cfg["text_config"]["mtp_num_hidden_layers"] = 0
    (dst_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (dst_dir / "hf_quant_config.json").write_text(json.dumps(hf_quant, indent=2) + "\n")

    skip = {"config.json", "model.safetensors.index.json", "hf_quant_config.json"}
    for item in src_dir.iterdir():
        if (
            item.is_file()
            and not item.name.endswith(".safetensors")
            and item.name not in skip
        ):
            shutil.copy2(item, dst_dir / item.name)

    report = {
        "source_model": str(src_dir),
        "exported_model": str(dst_dir),
        "elapsed_s": round(time.monotonic() - t_total, 2),
        "total_size_gb": round(total_bytes / 1e9, 3),
        "nvfp4_layers": len(nvfp4_errors),
        "fp8_layers": len(fp8_errors),
        "nvfp4_rel_err_mean": round(
            sum(nvfp4_errors.values()) / max(len(nvfp4_errors), 1), 6
        ),
        "fp8_rel_err_mean": round(
            sum(fp8_errors.values()) / max(len(fp8_errors), 1), 6
        ),
        "calibration": calib_stats,
    }
    (dst_dir / "nvfp4_export_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2), flush=True)


def main() -> None:
    """CLI entrypoint for Qwen3.8-27B Four-Six NVFP4+FP8 export."""
    ap = argparse.ArgumentParser(
        description="Four-Six MIXED_PRECISION (NVFP4 + FP8) exporter for Qwen3.8-27B."
    )
    ap.add_argument("--src", type=Path, required=True, help="Source BF16 checkpoint")
    ap.add_argument(
        "--dst", type=Path, required=True, help="Output NVFP4+FP8 directory"
    )
    ap.add_argument("--calib-images", type=Path, default=None)
    args = ap.parse_args()
    export_checkpoint(args.src, args.dst, args.calib_images)


if __name__ == "__main__":
    main()
