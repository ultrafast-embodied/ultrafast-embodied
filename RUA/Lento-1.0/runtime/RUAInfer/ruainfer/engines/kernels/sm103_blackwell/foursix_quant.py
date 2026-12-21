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

"""Four-Six adaptive NVFP4 (M=4/M=6) and static FP8 quantization helpers.

Lazy-imports ``torch`` so pure-CPU metadata/config helpers work without CUDA/PyTorch.
"""

from __future__ import annotations

from typing import Any

E2M1_MAX = 6.0
E4M3_MAX = 448.0
_E2M1_BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_E2M1_TABLE = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def build_qwen38_quant_layer_spec(
    num_layers: int = 64,
) -> tuple[dict[str, str], list[tuple[str, ...]]]:
    """Return ``(layer_name -> 'NVFP4'|'FP8', sibling_groups)`` for Qwen3.8-27B.

    MLP (``gate_proj``, ``up_proj``, ``down_proj``) and ``lm_head`` use NVFP4
    (``group_size=16``); GDN and full-attention linear layers use static FP8.
    """
    spec: dict[str, str] = {}
    siblings: list[tuple[str, ...]] = []
    for i in range(num_layers):
        base = f"model.language_model.layers.{i}"
        if i % 4 == 3:
            q = f"{base}.self_attn.q_proj"
            k = f"{base}.self_attn.k_proj"
            v = f"{base}.self_attn.v_proj"
            o = f"{base}.self_attn.o_proj"
            for name in (q, k, v, o):
                spec[name] = "FP8"
            siblings.append((q, k, v))
        else:
            qkv = f"{base}.linear_attn.in_proj_qkv"
            z = f"{base}.linear_attn.in_proj_z"
            out = f"{base}.linear_attn.out_proj"
            for name in (qkv, z, out):
                spec[name] = "FP8"
            siblings.append((qkv, z))
        gate = f"{base}.mlp.gate_proj"
        up = f"{base}.mlp.up_proj"
        down = f"{base}.mlp.down_proj"
        for name in (gate, up, down):
            spec[name] = "NVFP4"
        siblings.append((gate, up))
    spec["lm_head"] = "NVFP4"
    return spec, siblings


def build_modelopt_mixed_quant_config(
    num_layers: int = 64,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build ModelOpt 0.48 MIXED_PRECISION ``config.json`` & ``hf_quant_config.json``."""
    spec, _ = build_qwen38_quant_layer_spec(num_layers)
    fp8_targets = sorted(k for k, v in spec.items() if v == "FP8")
    nvfp4_targets = sorted(k for k, v in spec.items() if v == "NVFP4")

    quantized_layers: dict[str, dict[str, Any]] = {}
    for k, algo in spec.items():
        if algo == "NVFP4":
            quantized_layers[k] = {"quant_algo": "NVFP4", "group_size": 16}
        else:
            quantized_layers[k] = {"quant_algo": "FP8"}

    config_quant = {
        "config_groups": {
            "group_0": {
                "input_activations": {"dynamic": False, "num_bits": 8, "type": "float"},
                "weights": {"dynamic": False, "num_bits": 8, "type": "float"},
                "targets": fp8_targets,
            },
            "group_1": {
                "input_activations": {
                    "dynamic": False,
                    "num_bits": 4,
                    "type": "float",
                    "group_size": 16,
                },
                "weights": {
                    "dynamic": False,
                    "num_bits": 4,
                    "type": "float",
                    "group_size": 16,
                },
                "targets": nvfp4_targets,
            },
        },
        "quantized_layers": quantized_layers,
        "ignore": [],
        "quant_algo": "MIXED_PRECISION",
        "producer": {"name": "modelopt", "version": "0.48.0"},
        "quant_method": "modelopt",
    }
    hf_quant = {
        "producer": {"name": "modelopt", "version": "0.48.0"},
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": None,
            "quantized_layers": quantized_layers,
        },
    }
    return config_quant, hf_quant


def _cast_fp4(scaled_weight: Any, bounds: Any) -> Any:
    import torch

    sign_bit = (scaled_weight < 0).to(torch.uint8)
    w_abs = scaled_weight.abs()
    ordinal = torch.searchsorted(bounds, w_abs, out_int32=True).to(torch.uint8)
    eq_odd = ((w_abs == 0.75) | (w_abs == 1.75) | (w_abs == 3.5)).to(torch.uint8)
    return (sign_bit << 3) + ordinal + eq_odd


def dequantize_nvfp4(
    packed: Any,
    block_scale: Any,
    weight_scale_2: Any,
    block_size: int = 16,
) -> Any:
    """Pure-PyTorch NVFP4 dequantizer."""
    import torch

    with torch.inference_mode():
        table = torch.tensor(_E2M1_TABLE, dtype=torch.float32, device=packed.device)
        n_rows, half_k = packed.shape
        k_dim = half_k * 2
        low = (packed & 0x0F).long()
        high = ((packed >> 4) & 0x0F).long()
        unpacked = torch.stack((table[low], table[high]), dim=-1).reshape(
            n_rows, k_dim // block_size, block_size
        )
        eff_scale = (block_scale.float() * weight_scale_2.float()).unsqueeze(-1)
        return (unpacked * eff_scale).reshape(n_rows, k_dim)


def quantize_nvfp4_foursix(
    weight: Any,
    weight_scale_2: Any | None = None,
    block_size: int = 16,
) -> tuple[Any, Any, Any, float, float]:
    """Four-Six adaptive NVFP4 (M=4 vs M=6 per-block MSE selection).

    Returns ``(packed_uint8, block_scale_fp8, weight_scale_2_fp32, rel_err, frac_m4)``.
    """
    import torch

    with torch.inference_mode():
        device = weight.device
        bounds = torch.tensor(_E2M1_BOUNDS, dtype=torch.float32, device=device)
        table = torch.tensor(_E2M1_TABLE, dtype=torch.float32, device=device)
        n_rows, k_dim = weight.shape
        if k_dim % block_size != 0:
            raise ValueError(
                f"k_dim={k_dim} must be divisible by block_size={block_size}"
            )
        if weight_scale_2 is None:
            w_amax = weight.detach().abs().max().float()
            ws2_f32 = (w_amax / (E2M1_MAX * E4M3_MAX)).clamp(min=1e-12)
        else:
            ws2_f32 = weight_scale_2.to(device=device, dtype=torch.float32)

        chunk_rows = 16384
        packed_out = torch.empty((n_rows, k_dim // 2), dtype=torch.uint8, device=device)
        scale_out = torch.empty(
            (n_rows, k_dim // block_size), dtype=torch.float8_e4m3fn, device=device
        )
        m4_count = 0
        total_blocks = 0
        diff_sq = 0.0
        ref_sq = 0.0

        for r0 in range(0, n_rows, chunk_rows):
            r1 = min(r0 + chunk_rows, n_rows)
            w = weight[r0:r1].float()
            w_blk = w.view(r1 - r0, k_dim // block_size, block_size)
            blk_amax = w_blk.abs().amax(dim=-1)

            s6 = (
                (blk_amax / (6.0 * ws2_f32))
                .clamp(min=2**-9, max=E4M3_MAX)
                .to(torch.float8_e4m3fn)
            )
            s4 = (
                (blk_amax / (4.0 * ws2_f32))
                .clamp(min=2**-9, max=E4M3_MAX)
                .to(torch.float8_e4m3fn)
            )
            zero_mask = blk_amax == 0
            if zero_mask.any():
                one_fp8 = torch.tensor(1.0, dtype=torch.float8_e4m3fn, device=device)
                s6 = torch.where(zero_mask, one_fp8, s6)
                s4 = torch.where(zero_mask, one_fp8, s4)

            eff6 = (s6.float() * ws2_f32).unsqueeze(-1)
            eff4 = (s4.float() * ws2_f32).unsqueeze(-1)
            q6 = _cast_fp4((w_blk / eff6).clamp(-6.0, 6.0), bounds)
            mse6 = (table[q6.long()] * eff6 - w_blk).pow(2).sum(dim=-1)
            q4 = _cast_fp4((w_blk / eff4).clamp(-6.0, 6.0), bounds)
            mse4 = (table[q4.long()] * eff4 - w_blk).pow(2).sum(dim=-1)

            use_m4 = mse4 < mse6
            m4_count += int(use_m4.sum().item())
            total_blocks += int(use_m4.numel())

            best_s = torch.where(use_m4, s4, s6)
            best_q = torch.where(use_m4.unsqueeze(-1), q4, q6).reshape(r1 - r0, k_dim)
            packed_chunk = (best_q[:, 1::2] << 4) | best_q[:, 0::2]

            scale_out[r0:r1] = best_s
            packed_out[r0:r1] = packed_chunk

            w_deq = dequantize_nvfp4(
                packed_chunk, best_s, ws2_f32, block_size=block_size
            )
            diff_sq += float((w_deq - w).pow(2).sum().item())
            ref_sq += float(w.pow(2).sum().item())

        rel_err = float((diff_sq / max(ref_sq, 1e-12)) ** 0.5)
        frac_m4 = m4_count / max(total_blocks, 1)
        return packed_out.cpu(), scale_out.cpu(), ws2_f32.cpu(), rel_err, frac_m4


def quantize_fp8_static(
    weight: Any,
    weight_scale: Any | None = None,
) -> tuple[Any, Any, float]:
    """Static per-tensor FP8 (``float8_e4m3fn``) quantization helper."""
    import torch

    with torch.inference_mode():
        if weight_scale is None:
            ws = (weight.detach().abs().max().float() / E4M3_MAX).clamp(min=1e-12)
        else:
            ws = weight_scale.to(device=weight.device, dtype=torch.float32)
        w_fp8 = (weight.float() / ws).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
        rel_err = float(
            (
                (w_fp8.float() * ws - weight.float()).norm()
                / weight.float().norm().clamp(min=1e-12)
            ).item()
        )
        return w_fp8.cpu(), ws.cpu(), rel_err
