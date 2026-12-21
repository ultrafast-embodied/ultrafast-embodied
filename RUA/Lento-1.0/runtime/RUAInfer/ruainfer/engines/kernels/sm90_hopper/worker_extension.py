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

"""vLLM 0.28.0 WorkerExtension for Hopper SM90 Qwen3.8-27B optimizations.

Provides independently toggleable, zero-external-dep runtime optimizations via env vars:
  - ``VLLM_H100_FUSED_GDN_MTP=1`` (default ON): Unlocks C++ ``cp.async`` fused GDN MTP decode +
    gating + L2 norm + ``RMSNormGated`` for ``Qwen3.8-27B`` (``HV/H = 3``, bypassed in stock
    vLLM 0.28.0 which hardcoded ``HV/H = 8`` and only built the CUDA op for SM100).
  - ``VLLM_H100_GDN_SPLITV=1`` (default OFF, Round-3 A/B): Uses Split-V=8 high-occupancy
    Hopper GDN MTP kernel for low/mid batch sizes (``num_reqs * HV < VLLM_H100_GDN_SPLITV_MAX_BLOCKS``),
    multiplying SM parallelism 8x (48 CTAs vs 6 CTAs at B=1) with zero precision change.
  - ``VLLM_H100_CACHE_GEMMA_NORM=1`` (default ON): Pre-caches FP32 ``(weight + 1.0)`` on every
    ``GemmaRMSNorm`` at safetensor load time, eliminating dynamic cast+add allocations across
    all 161 norm boundaries per decode step.
  - ``VLLM_H100_BF16_GEMMA_NORM_FUSION=1`` (default OFF): Pre-caches BF16 ``(weight + 1.0)`` in
    a non-persistent buffer populated via ``weight_loader``, unlocking vLLM's native Inductor
    ``allreduce_rms_fusion`` (FlashInfer MNNVL NVSwitch multicast) and FP8 ``rms_quant_fusion``.
  - ``VLLM_H100_FUSED_QK_MROPE_GATE=1`` (default OFF, Round-3 A/B): Fuses Q/gate split +
    FP32 QK-GemmaRMSNorm + interleaved M-RoPE + BF16 sigmoid(gate) across all 17 Full-Attention
    & MTP layers (collapsing 9 kernels/layer into 1 custom CUDA op + 1 mul, zero precision drift).
  - ``VLLM_H100_FUSED_MTP_PRE_FC=1`` (default OFF, Round-3 A/B): Fuses MTP
    ``pre_fc_norm_embedding`` + ``pre_fc_norm_hidden`` + ``torch.cat`` into 1 CUDA kernel.
  - ``VLLM_H100_FUSED_DFLASH2_CONV=1`` (default OFF, Round-3 A/B): Fuses DFlash2
    ``DFlashGroupedConv._convolve`` (20 calls/draft step) into 1 CUDA kernel per call.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import torch

from .cuda_extension import load_hopper_ops

logger = logging.getLogger("vllm.hopper_worker_ext")

_WORKER_HOOKS_INSTALLED = False
_GDN_DISPATCH_LOGGED = False
_OPS_MOD: Any = None
_CUSTOM_OPS_REGISTERED = False


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _register_r3_custom_ops(ops_mod: Any) -> None:
    """Register Round-3 Hopper CUDA kernels as Dynamo/CUDAGraph-safe vLLM custom ops."""
    global _OPS_MOD, _CUSTOM_OPS_REGISTERED
    _OPS_MOD = ops_mod
    if _CUSTOM_OPS_REGISTERED:
        return
    _CUSTOM_OPS_REGISTERED = True

    from vllm.utils.torch_utils import direct_register_custom_op

    def _h100_qk_mrope_gate_impl(
        qkv: torch.Tensor,
        q_weight_plus1: torch.Tensor,
        k_weight_plus1: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        positions: torch.Tensor,
        num_q_heads: int,
        num_kv_heads: int,
        eps: float,
        mrope_s0: int,
        mrope_s1: int,
        mrope_s2: int,
        mrope_interleaved: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_tok = qkv.shape[0]
        q_out = torch.empty(
            (n_tok, num_q_heads * 256), dtype=qkv.dtype, device=qkv.device
        )
        k_out = torch.empty(
            (n_tok, num_kv_heads * 256), dtype=qkv.dtype, device=qkv.device
        )
        gate_sig = torch.empty(
            (n_tok, num_q_heads * 256), dtype=qkv.dtype, device=qkv.device
        )
        _OPS_MOD.fused_qk_rmsnorm_mrope_gate_h100(
            qkv,
            q_weight_plus1,
            k_weight_plus1,
            cos_sin_cache,
            positions,
            q_out,
            k_out,
            gate_sig,
            num_q_heads,
            num_kv_heads,
            eps,
            mrope_s0,
            mrope_s1,
            mrope_s2,
            mrope_interleaved,
        )
        return q_out, k_out, gate_sig

    def _h100_qk_mrope_gate_fake(
        qkv: torch.Tensor,
        q_weight_plus1: torch.Tensor,
        k_weight_plus1: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        positions: torch.Tensor,
        num_q_heads: int,
        num_kv_heads: int,
        eps: float,
        mrope_s0: int,
        mrope_s1: int,
        mrope_s2: int,
        mrope_interleaved: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_tok = qkv.shape[0]
        q_out = torch.empty(
            (n_tok, num_q_heads * 256), dtype=qkv.dtype, device=qkv.device
        )
        k_out = torch.empty(
            (n_tok, num_kv_heads * 256), dtype=qkv.dtype, device=qkv.device
        )
        gate_sig = torch.empty(
            (n_tok, num_q_heads * 256), dtype=qkv.dtype, device=qkv.device
        )
        return q_out, k_out, gate_sig

    direct_register_custom_op(
        op_name="h100_qk_mrope_gate",
        op_func=_h100_qk_mrope_gate_impl,
        fake_impl=_h100_qk_mrope_gate_fake,
    )

    def _h100_dual_gemma_rmsnorm_cat_impl(
        inputs_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        w_emb_plus1: torch.Tensor,
        w_hid_plus1: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        out = torch.empty(
            (inputs_embeds.shape[0], inputs_embeds.shape[1] * 2),
            dtype=inputs_embeds.dtype,
            device=inputs_embeds.device,
        )
        _OPS_MOD.fused_dual_gemma_rmsnorm_cat_h100(
            inputs_embeds, hidden_states, w_emb_plus1, w_hid_plus1, out, eps
        )
        return out

    def _h100_dual_gemma_rmsnorm_cat_fake(
        inputs_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        w_emb_plus1: torch.Tensor,
        w_hid_plus1: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        return torch.empty(
            (inputs_embeds.shape[0], inputs_embeds.shape[1] * 2),
            dtype=inputs_embeds.dtype,
            device=inputs_embeds.device,
        )

    direct_register_custom_op(
        op_name="h100_dual_gemma_rmsnorm_cat",
        op_func=_h100_dual_gemma_rmsnorm_cat_impl,
        fake_impl=_h100_dual_gemma_rmsnorm_cat_fake,
    )

    def _h100_dflash2_grouped_conv_impl(
        hidden_states: torch.Tensor,
        delta: torch.Tensor,
        base_side: torch.Tensor,
        block_size: int,
        group_size: int,
    ) -> torch.Tensor:
        out = torch.empty_like(hidden_states)
        _OPS_MOD.fused_dflash2_grouped_conv_h100(
            hidden_states, delta, base_side, out, block_size, group_size
        )
        return out

    def _h100_dflash2_grouped_conv_fake(
        hidden_states: torch.Tensor,
        delta: torch.Tensor,
        base_side: torch.Tensor,
        block_size: int,
        group_size: int,
    ) -> torch.Tensor:
        return torch.empty_like(hidden_states)

    direct_register_custom_op(
        op_name="h100_dflash2_grouped_conv",
        op_func=_h100_dflash2_grouped_conv_impl,
        fake_impl=_h100_dflash2_grouped_conv_fake,
    )


def _install_fused_gdn_mtp_hook(ops_mod: Any, *, splitv_max_blocks: int) -> bool:
    """Patch QwenGatedDeltaNetAttention so HV/H=3 (Qwen3.8-27B) uses the Hopper CUDA MTP kernel."""
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as qgdn

    cls = qgdn.QwenGatedDeltaNetAttention
    if getattr(cls, "_h100_gdn_mtp_patched", False):
        return True

    max_tokens = getattr(qgdn, "MAX_FUSED_GDN_MTP_TOKENS", 8)
    valid_state_dtypes = getattr(
        qgdn, "FUSED_GDN_STATE_DTYPES", (torch.float32, torch.bfloat16)
    )

    def _can_use_fused_gdn_mtp_decode_h100(self: Any, attn_metadata: Any) -> bool:
        state_indices = attn_metadata.spec_state_indices_tensor
        return (
            attn_metadata.spec_sequence_masks is not None
            and attn_metadata.num_decodes == 0
            and attn_metadata.num_spec_decodes > 0
            and self.kv_cache[1].dtype in valid_state_dtypes
            and self.num_k_heads > 0
            and self.num_v_heads % self.num_k_heads == 0
            and state_indices is not None
            and state_indices.size(1) <= max_tokens
        )

    def _forward_core_decode_spec_post_conv_fused_norm_h100(
        self: Any,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        output_gate: torch.Tensor,
        core_attn_out: torch.Tensor,
        attn_metadata: Any,
    ) -> None:
        global _GDN_DISPATCH_LOGGED
        state_indices = attn_metadata.spec_state_indices_tensor
        cu_seqlens = attn_metadata.spec_query_start_loc
        num_accepted_tokens = attn_metadata.num_accepted_tokens
        assert state_indices is not None
        assert cu_seqlens is not None
        assert num_accepted_tokens is not None

        num_requests = attn_metadata.num_spec_decodes
        if not _GDN_DISPATCH_LOGGED:
            _GDN_DISPATCH_LOGGED = True
            logger.info(
                "[HopperExt] DISPATCHED fused_gdn_decode_post_conv_mtp_h100 "
                "(num_reqs=%d, max_T=%d, HV=%d, H=%d, state_dtype=%s, splitv_max_blocks=%d)",
                num_requests,
                state_indices.size(1),
                self.num_v_heads,
                self.num_k_heads,
                self.kv_cache[1].dtype,
                splitv_max_blocks,
            )
        if splitv_max_blocks > 0:
            ops_mod.fused_gdn_decode_post_conv_mtp_splitv_h100(
                mixed_qkv,
                a,
                b,
                self.A_log,
                self.dt_bias,
                state_indices[:num_requests],
                cu_seqlens[: num_requests + 1],
                num_accepted_tokens[:num_requests],
                self.kv_cache[1],
                output_gate,
                self.norm.weight,
                core_attn_out,
                float(self.head_k_dim**-0.5),
                float(self.layer_norm_epsilon),
                splitv_max_blocks,
            )
        else:
            ops_mod.fused_gdn_decode_post_conv_mtp_h100(
                mixed_qkv,
                a,
                b,
                self.A_log,
                self.dt_bias,
                state_indices[:num_requests],
                cu_seqlens[: num_requests + 1],
                num_accepted_tokens[:num_requests],
                self.kv_cache[1],
                output_gate,
                self.norm.weight,
                core_attn_out,
                float(self.head_k_dim**-0.5),
                float(self.layer_norm_epsilon),
            )

    orig_init = cls.__init__

    def _init_h100(self: Any, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        if not getattr(self, "gqa_interleaved_layout", True):
            self.enable_fused_gdn_decode = True

    cls.__init__ = _init_h100
    cls._can_use_fused_gdn_mtp_decode = _can_use_fused_gdn_mtp_decode_h100
    cls._forward_core_decode_spec_post_conv_fused_norm = (
        _forward_core_decode_spec_post_conv_fused_norm_h100
    )
    cls._h100_gdn_mtp_patched = True
    logger.info(
        "[HopperExt] Unlocked C++ cp.async fused GDN MTP decode for HV/H=3 (splitv_max_blocks=%d)",
        splitv_max_blocks,
    )
    return True


def _install_gemma_norm_hooks(*, want_cache_norm: bool, want_bf16_fusion: bool) -> bool:
    """Install FP32 (weight+1.0) caching and/or BF16 native Inductor MNNVL fusion on GemmaRMSNorm."""
    import vllm.ir as ir
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader

    if getattr(GemmaRMSNorm, "_h100_norm_patched", False):
        return True

    orig_init = GemmaRMSNorm.__init__

    def _init_patched(self: Any, hidden_size: int, eps: float = 1e-6) -> None:
        orig_init(self, hidden_size, eps=eps)
        if want_bf16_fusion:
            self.register_buffer(
                "_h100_bf16_w_plus_1",
                torch.ones(
                    hidden_size, dtype=torch.bfloat16, device=self.weight.device
                ),
                persistent=False,
            )
        if want_cache_norm:
            self.register_buffer(
                "_h100_fp32_w_plus_1",
                torch.ones(hidden_size, dtype=torch.float32, device=self.weight.device),
                persistent=False,
            )

        def _gemma_weight_loader(
            param: torch.nn.Parameter, loaded_weight: torch.Tensor
        ) -> None:
            default_weight_loader(param, loaded_weight)
            w_fp32 = param.detach().float() + 1.0
            if want_cache_norm and hasattr(self, "_h100_fp32_w_plus_1"):
                self._h100_fp32_w_plus_1.copy_(w_fp32)
            if want_bf16_fusion and hasattr(self, "_h100_bf16_w_plus_1"):
                self._h100_bf16_w_plus_1.copy_(w_fp32.to(torch.bfloat16))

        self.weight.weight_loader = _gemma_weight_loader

    def _forward_patched(
        self: Any,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if want_bf16_fusion and x.dtype == torch.bfloat16:
            w = self._h100_bf16_w_plus_1
        elif want_cache_norm:
            w = self._h100_fp32_w_plus_1
        else:
            w = self.weight.float() + 1.0
        if residual is None:
            return ir.ops.rms_norm(x, w, self.variance_epsilon)
        return ir.ops.fused_add_rms_norm(x, residual, w, self.variance_epsilon)

    GemmaRMSNorm.__init__ = _init_patched
    GemmaRMSNorm.forward_native = _forward_patched
    GemmaRMSNorm.forward_cuda = _forward_patched
    GemmaRMSNorm._h100_norm_patched = True
    logger.info(
        "[HopperExt] Installed GemmaRMSNorm hook (cache_fp32=%s, native_bf16_ar_rms_fusion=%s)",
        want_cache_norm,
        want_bf16_fusion,
    )
    return True


def _install_fused_qk_mrope_gate_hook() -> bool:
    """Fuse Q/gate split + FP32 QK-GemmaRMSNorm + interleaved M-RoPE + BF16 sigmoid gate."""
    from vllm.model_executor.models.qwen3_next import Qwen3NextAttention

    if getattr(Qwen3NextAttention, "_h100_qk_mrope_patched", False):
        return True

    orig_forward = Qwen3NextAttention.forward

    def _forward_h100(
        self: Any,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        if (
            self.attn_output_gate
            and self.head_dim == 256
            and getattr(self.rotary_emb, "rotary_dim", 0) == 64
            and getattr(self.rotary_emb, "is_neox_style", False)
            and hidden_states.dtype == torch.bfloat16
        ):
            qkv, _ = self.qkv_proj(hidden_states)
            v = qkv.narrow(-1, self.q_size * 2 + self.kv_size, self.kv_size)
            qw = getattr(self.q_norm, "_h100_fp32_w_plus_1", None)
            kw = getattr(self.k_norm, "_h100_fp32_w_plus_1", None)
            if qw is None:
                qw = self.q_norm.weight.float() + 1.0
            if kw is None:
                kw = self.k_norm.weight.float() + 1.0
            ms = getattr(self.rotary_emb, "mrope_section", None) or [11, 11, 10]
            mi = bool(getattr(self.rotary_emb, "mrope_interleaved", True))
            q, k, gate_sig = torch.ops.vllm.h100_qk_mrope_gate(
                qkv,
                qw,
                kw,
                self.rotary_emb.cos_sin_cache,
                positions,
                self.num_heads,
                self.num_kv_heads,
                float(self.q_norm.variance_epsilon),
                int(ms[0]),
                int(ms[1]),
                int(ms[2]),
                mi,
            )
            attn_output = self.attn(q, k, v)
            attn_output = attn_output * gate_sig
            output, _ = self.o_proj(attn_output)
            return output
        return orig_forward(self, positions, hidden_states)

    Qwen3NextAttention.forward = _forward_h100
    Qwen3NextAttention._h100_qk_mrope_patched = True
    logger.info(
        "[HopperExt] Installed fused QK-GemmaRMSNorm + interleaved M-RoPE + sigmoid gate hook"
    )
    return True


def _install_fused_mtp_pre_fc_hook() -> bool:
    """Fuse Qwen3_5MultiTokenPredictor pre_fc_norm_embedding + pre_fc_norm_hidden + cat."""
    from vllm.distributed import get_pp_group, tensor_model_parallel_all_gather
    from vllm.model_executor.models.qwen3_5_mtp import Qwen3_5MultiTokenPredictor
    from vllm.model_executor.models.utils import sequence_parallel_chunk
    from vllm.sequence import IntermediateTensors

    if getattr(Qwen3_5MultiTokenPredictor, "_h100_pre_fc_patched", False):
        return True

    def _forward_h100(
        self: Any,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        if get_pp_group().is_first_rank:
            if inputs_embeds is None:
                inputs_embeds = self.embed_input_ids(input_ids)
            assert hidden_states.shape[-1] == inputs_embeds.shape[-1]
            if (
                inputs_embeds.dtype == torch.bfloat16
                and hidden_states.dtype == torch.bfloat16
            ):
                w_emb = getattr(self.pre_fc_norm_embedding, "_h100_fp32_w_plus_1", None)
                w_hid = getattr(self.pre_fc_norm_hidden, "_h100_fp32_w_plus_1", None)
                if w_emb is None:
                    w_emb = self.pre_fc_norm_embedding.weight.float() + 1.0
                if w_hid is None:
                    w_hid = self.pre_fc_norm_hidden.weight.float() + 1.0
                hidden_states = torch.ops.vllm.h100_dual_gemma_rmsnorm_cat(
                    inputs_embeds,
                    hidden_states,
                    w_emb,
                    w_hid,
                    float(self.pre_fc_norm_embedding.variance_epsilon),
                )
            else:
                inputs_embeds = self.pre_fc_norm_embedding(inputs_embeds)
                hidden_states = self.pre_fc_norm_hidden(hidden_states)
                hidden_states = torch.cat([inputs_embeds, hidden_states], dim=-1)
            hidden_states = self.fc(hidden_states)
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        current_step_idx = spec_step_idx % self.num_mtp_layers
        mtp_layer = self.layers[current_step_idx]
        if mtp_layer.use_attn_reduce_scatter_for_moe:
            assert hidden_states.shape[0] == positions.shape[-1]
            hidden_states = sequence_parallel_chunk(hidden_states)
            assert residual is None
        hidden_states, residual = mtp_layer(
            positions=positions,
            hidden_states=hidden_states,
            residual=residual,
        )

        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual}
            )

        hidden_states, _ = self.norm(hidden_states, residual)
        if mtp_layer.use_attn_reduce_scatter_for_moe:
            hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)
            hidden_states = hidden_states[: positions.shape[-1]]
        return hidden_states

    Qwen3_5MultiTokenPredictor.forward = _forward_h100
    Qwen3_5MultiTokenPredictor._h100_pre_fc_patched = True
    logger.info("[HopperExt] Installed fused MTP dual GemmaRMSNorm + concat hook")
    return True


def _install_fused_dflash2_conv_hook() -> bool:
    """Replace DFlashGroupedConv._convolve with single-kernel Hopper CUDA op."""
    try:
        from vllm.model_executor.models.qwen3_dflash2 import DFlashGroupedConv
    except Exception as exc:
        logger.warning("[HopperExt] DFlash2 module unavailable (%s)", exc)
        return False

    if getattr(DFlashGroupedConv, "_h100_conv_patched", False):
        return True

    orig_convolve = DFlashGroupedConv._convolve

    def _convolve_h100(
        self: Any, hidden_states: torch.Tensor, delta: torch.Tensor, side: int
    ) -> torch.Tensor:
        if (
            hidden_states.dtype == torch.bfloat16
            and delta.dtype == torch.bfloat16
            and self.base_kernel.dtype == torch.bfloat16
        ):
            return torch.ops.vllm.h100_dflash2_grouped_conv(
                hidden_states,
                delta,
                self.base_kernel[side],
                int(self.block_size),
                int(self.group_size),
            )
        return orig_convolve(self, hidden_states, delta, side)

    DFlashGroupedConv._convolve = _convolve_h100
    DFlashGroupedConv._h100_conv_patched = True
    logger.info("[HopperExt] Installed fused DFlash2 grouped causal conv hook")
    return True


def _install_hopper_worker_hooks() -> None:
    global _WORKER_HOOKS_INSTALLED
    if _WORKER_HOOKS_INSTALLED:
        return
    _WORKER_HOOKS_INSTALLED = True

    want_gdn_mtp = _env_flag("VLLM_H100_FUSED_GDN_MTP", True)
    want_gdn_splitv = _env_flag("VLLM_H100_GDN_SPLITV", False)
    splitv_max_blocks = (
        _env_int("VLLM_H100_GDN_SPLITV_MAX_BLOCKS", 96) if want_gdn_splitv else 0
    )
    want_cache_norm = _env_flag("VLLM_H100_CACHE_GEMMA_NORM", True)
    want_bf16_fusion = _env_flag("VLLM_H100_BF16_GEMMA_NORM_FUSION", False)
    want_qk_mrope_gate = _env_flag("VLLM_H100_FUSED_QK_MROPE_GATE", False)
    want_mtp_pre_fc = _env_flag("VLLM_H100_FUSED_MTP_PRE_FC", False)
    want_dflash2_conv = _env_flag("VLLM_H100_FUSED_DFLASH2_CONV", False)

    need_cuda_ext = (
        want_gdn_mtp or want_qk_mrope_gate or want_mtp_pre_fc or want_dflash2_conv
    )
    ops_mod = None
    if need_cuda_ext:
        try:
            ops_mod = load_hopper_ops()
            _register_r3_custom_ops(ops_mod)
        except Exception as exc:
            logger.warning("[HopperExt] Failed to load CUDA extension (%s)", exc)

    if want_gdn_mtp and ops_mod is not None:
        _install_fused_gdn_mtp_hook(ops_mod, splitv_max_blocks=splitv_max_blocks)

    if want_cache_norm or want_bf16_fusion or want_qk_mrope_gate or want_mtp_pre_fc:
        _install_gemma_norm_hooks(
            want_cache_norm=want_cache_norm or want_qk_mrope_gate or want_mtp_pre_fc,
            want_bf16_fusion=want_bf16_fusion,
        )

    if want_qk_mrope_gate and ops_mod is not None:
        _install_fused_qk_mrope_gate_hook()

    if want_mtp_pre_fc and ops_mod is not None:
        _install_fused_mtp_pre_fc_hook()

    if want_dflash2_conv and ops_mod is not None:
        _install_fused_dflash2_conv_hook()


class HopperQwen38WorkerExtension:
    """vLLM ``--worker-extension-cls`` installing Hopper SM90 Qwen3.8-27B hooks cleanly.

    Uses ``__new__`` because vLLM appends ``worker_extension_cls`` to ``Worker.__bases__``
    after ``WorkerBase`` (whose ``__init__`` does not invoke ``super().__init__()``) and
    asserts zero non-dunder attribute collisions with ``Worker``.
    """

    def __new__(cls, *args: Any, **kwargs: Any) -> HopperQwen38WorkerExtension:
        instance = super().__new__(cls)
        _install_hopper_worker_hooks()
        return instance
