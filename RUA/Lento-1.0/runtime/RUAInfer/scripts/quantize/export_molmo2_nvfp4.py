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

"""Standalone Four-Six W4A16_NVFP4 exporter for Molmo2-8B (vision preserved in BF16)."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from ruainfer.engines.kernels.sm103_blackwell.foursix_quant import (
    quantize_nvfp4_foursix,
)


def export_molmo2_nvfp4(src_dir: Path, dst_dir: Path) -> None:
    """Export Molmo2-8B LLM layers to ``W4A16_NVFP4`` while keeping vision BF16."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    t0 = time.monotonic()
    dst_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((src_dir / "config.json").read_text())
    num_layers = int(cfg["text_config"]["num_hidden_layers"])

    quant_targets: set[str] = {"lm_head"}
    for i in range(num_layers):
        for suf in (
            "self_attn.att_proj",
            "self_attn.attn_out",
            "mlp.ff_proj",
            "mlp.ff_out",
        ):
            quant_targets.add(f"model.transformer.blocks.{i}.{suf}")

    src_index = json.loads((src_dir / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def load_src(k: str) -> torch.Tensor:
        with safe_open(str(src_dir / src_index[k]), framework="pt", device="cpu") as sf:
            return sf.get_tensor(k)

    pending: dict[str, torch.Tensor] = {}
    pending_bytes = 0
    shard_max_bytes = 4_800_000_000
    temp_shards: list[tuple[Path, list[str]]] = []
    total_bytes = 0
    errors: dict[str, float] = {}

    def flush() -> None:
        nonlocal pending, pending_bytes, total_bytes
        if not pending:
            return
        idx = len(temp_shards) + 1
        p = dst_dir / f".tmp_shard_{idx:05d}.safetensors"
        save_file(pending, str(p), metadata={"format": "pt"})
        temp_shards.append((p, list(pending.keys())))
        total_bytes += p.stat().st_size
        pending = {}
        pending_bytes = 0

    def add(name: str, tensor: torch.Tensor) -> None:
        nonlocal pending_bytes
        tc = tensor.contiguous()
        nb = tc.numel() * tc.element_size()
        if pending and pending_bytes + nb > shard_max_bytes:
            flush()
        pending[name] = tc
        pending_bytes += nb

    for key in sorted(src_index):
        layer_name = key[: -len(".weight")] if key.endswith(".weight") else None
        if layer_name is not None and layer_name in quant_targets:
            w_gpu = load_src(key).to("cuda:0")
            w_q, w_s, ws2, rel_err, _ = quantize_nvfp4_foursix(w_gpu, block_size=16)
            errors[layer_name] = rel_err
            add(f"{layer_name}.weight", w_q)
            add(f"{layer_name}.weight_scale", w_s)
            add(f"{layer_name}.weight_scale_2", ws2)
            add(f"{layer_name}.input_scale", torch.tensor(1.0, dtype=torch.float32))
            del w_gpu
        else:
            t = load_src(key)
            if t.dtype == torch.float32 and ("vision_backbone" in key or "wte" in key):
                t = t.to(torch.bfloat16)
            add(key, t)

    flush()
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
    cfg["dtype"] = "bfloat16"
    cfg["quantization_config"] = {
        "quant_method": "modelopt",
        "quant_algo": "W4A16_NVFP4",
        "group_size": 16,
        "kv_cache_quant_algo": None,
        "ignore": ["vision_backbone*", "model.vision_backbone*"],
        "exclude_modules": ["vision_backbone*", "model.vision_backbone*"],
        "producer": {"name": "modelopt", "version": "0.48.0"},
    }
    (dst_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (dst_dir / "hf_quant_config.json").write_text(
        json.dumps(
            {
                "producer": {"name": "modelopt", "version": "0.48.0"},
                "quantization": {
                    "quant_algo": "W4A16_NVFP4",
                    "group_size": 16,
                    "kv_cache_quant_algo": None,
                    "exclude_modules": ["vision_backbone*", "model.vision_backbone*"],
                },
            },
            indent=2,
        )
        + "\n"
    )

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
        "elapsed_s": round(time.monotonic() - t0, 2),
        "total_size_gb": round(total_bytes / 1e9, 3),
        "quantized_layers": len(errors),
        "rel_err_mean": round(sum(errors.values()) / max(len(errors), 1), 6),
    }
    (dst_dir / "nvfp4_export_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2), flush=True)


def main() -> None:
    """CLI entrypoint for Molmo2-8B W4A16_NVFP4 export."""
    ap = argparse.ArgumentParser(
        description="Four-Six W4A16_NVFP4 exporter for Molmo2-8B."
    )
    ap.add_argument("--src", type=Path, required=True, help="Source BF16 checkpoint")
    ap.add_argument("--dst", type=Path, required=True, help="Output NVFP4 directory")
    args = ap.parse_args()
    export_molmo2_nvfp4(args.src, args.dst)


if __name__ == "__main__":
    main()
