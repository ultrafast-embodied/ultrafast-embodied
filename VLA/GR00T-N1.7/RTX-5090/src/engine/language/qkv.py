"""Shared-input FP8 QKV producer with explicit FP16 RMSNorm/RoPE rounding boundaries."""
import torch


def prepare(attn):
    layers = (attn.q_proj, attn.k_proj, attn.v_proj)
    assert attn.head_dim == 128
    assert all(torch.equal(x.activation_scale, layers[0].activation_scale) for x in layers)
    assert all(x.bias is None for x in layers)
    attn.qkv_sizes = tuple(x.q.shape[0] for x in layers)
    assert all(torch.equal(x.scale, layers[0].scale) for x in layers)
    attn.register_buffer("packed_qkv_weight", torch.cat([x.q for x in layers]).contiguous())
