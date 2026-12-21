from engine import LIB_DIR

"""One 128-CTA grid for ViT FFN, with a barrier per 64-row group."""
import ctypes as C

import torch
from engine.vision.table import compress
from engine.vision.gelu import make_table
from engine.vision.norm import normalize

_lib = C.CDLL(str(LIB_DIR.joinpath("kv_ffn.so")))
_lib.run_ffn.argtypes = [C.c_void_p] * 14 + [C.c_uint64]
_lib.run_ffn.restype = C.c_int


def tile_weight(w, k_first=False):
    """One pre-swizzled 64x64 tile per 4096-byte chunk. Preserve all FP8 bits."""
    n, k = w.shape
    t = w.view(torch.uint8).reshape(n // 64, 64, k // 64, 4, 16).permute(0, 2, 1, 3, 4)
    if k_first:
        t = t.transpose(0, 1)
    i = torch.arange(64, device=w.device)
    j = torch.arange(4, device=w.device)
    t = t[:, :, i[:, None], j[None, :] ^ ((i[:, None] >> 1) & 3), :]
    return t.contiguous().reshape(n, k).view(w.dtype)


def forward(b, x, residual):
    up, down = b.mlp.linear_fc1, b.mlp.linear_fc2
    if not hasattr(b, "_vit_ffn_state"):
        b._up_tiled = tile_weight(up.q, k_first=True)
        b._down_tiled = tile_weight(down.q, k_first=False)
        s = down.activation_scale
        table = torch.empty(65536, device=s.device, dtype=torch.float8_e4m3fn)
        make_table[(256,)](s, table, b._gelu_tanh, 256, num_warps=4, enable_fp_fusion=False)
        b._vit_ffn_state = (compress(table), torch.zeros(256, device=x.device, dtype=torch.int32))
    table, signals = b._vit_ffn_state
    tmp = x.new_empty((512, 4096))
    y = torch.empty_like(residual)
    inputs = (
        x,
        b._up_tiled,
        up.activation_scale,
        up.scale,
        up.bias,
        table,
        tmp,
        b._down_tiled,
        down.activation_scale,
        down.scale,
        down.bias,
        residual,
        y,
        signals,
    )
    status = _lib.run_ffn(*(t.data_ptr() for t in inputs), torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError(status)
    nxt = b._next_vision() if b._next_vision else None
    if nxt is not None:
        q = torch.empty_like(x)
        norm = nxt.norm1
        normalize[(512,)](
            norm.weight,
            norm.bias,
            nxt.attn.qkv.activation_scale,
            y,
            q,
            1024,
            norm.eps,
            num_warps=4,
            enable_fp_fusion=False,
        )
        nxt._incoming_h = y
        nxt._incoming_q = q
    return y
