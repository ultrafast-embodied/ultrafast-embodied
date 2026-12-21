import torch
from engine.vision.attention import run as attention_run
from engine.vision.qkv import qkv_rope


def vision(self, h, cu_seqlens, rotary_pos_emb=None, position_embeddings=None, **kwargs):
    from engine.common.normalization import normalized

    if hasattr(self, "_incoming_h") and h.data_ptr() == self._incoming_h.data_ptr():
        q = self._incoming_q
    else:
        _, q = normalized(h, self.norm1, self.attn.qkv.activation_scale)
    shape = (2, 16, 256, 64)
    a = torch.empty(shape, device=h.device, dtype=torch.float16)
    k = torch.empty_like(a)
    v = torch.empty_like(a)
    lin = self.attn.qkv
    if not hasattr(lin, "_qkv_tiled"):
        from engine.vision.ffn import tile_weight

        lin._qkv_tiled = tile_weight(lin.q)
    qkv_rope[(8, 48)](
        q,
        lin._qkv_tiled,
        lin.activation_scale,
        lin.scale,
        lin.bias,
        *position_embeddings,
        a,
        k,
        v,
        512,
        1024,
        64,
        64,
        64,
        64,
        num_warps=4,
        num_stages=3,
        enable_fp_fusion=False
    )
    out = attention_run(a, k, v, self.attn.proj.activation_scale)

    from engine.vision.output import project as fused_o

    residual, q = fused_o(self, out, h)
    from engine.vision.ffn import forward

    return forward(self, q, residual)
