"""Preserve the four-way FP8 reduction while fusing the Merger epilogue."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def fp8_scale(x, s):
    inv = tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0,$1;",
        constraints="=f,f",
        args=[s],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    return x * inv


@triton.jit
def finish_gelu(P, XS, WS, B, S, Y, M: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < M * N
    v = tl.full((BLOCK,), 0.0, tl.float32)
    for split in tl.static_range(4):
        v = v + tl.load(P + split * M * N + i, valid, other=0.0)
    v = (v * (tl.load(XS) * tl.load(WS))).to(tl.float16).to(tl.float32)
    v = (v + tl.load(B + i % N, valid, other=0.0).to(tl.float32)).to(tl.float16).to(tl.float32)
    v = (v * 0.5 * (1.0 + libdevice.erf(v * 0.7071067811865476))).to(tl.float16).to(tl.float32)
    v = tl.minimum(tl.maximum(fp8_scale(v, tl.load(S)), -448.0), 448.0)
    tl.store(Y + i, v.to(tl.float8e4nv), valid)


def merger(self, x):
    from engine.common.normalization import normalized
    from engine.conditioning.tma import merger_part

    h = x.reshape(-1, self.hidden_size) if self.use_postshuffle_norm else x
    _, q = normalized(h, self.norm, self.linear_fc1.activation_scale)
    q = q.reshape(-1, self.hidden_size)
    m = q.shape[0]
    up = self.linear_fc1
    down = self.linear_fc2
    n, k = up.q.shape
    p = torch.empty((4, m, n), device=x.device, dtype=torch.float32)
    aq = torch.empty((m, n), device=x.device, dtype=torch.float8_e4m3fn)
    merger_part(up, q, p)
    finish_gelu[(triton.cdiv(m * n, 256),)](
        p,
        up.activation_scale,
        up.scale,
        up.bias,
        down.activation_scale,
        aq,
        m,
        n,
        256,
        num_warps=4,
        enable_fp_fusion=False,
    )
    from engine.common.split_gemm import split_finish

    n, k = down.q.shape
    p = torch.empty((4, m, n), device=x.device, dtype=torch.float32)
    merger_part(down, aq, p)
    y = torch.empty((m, n), device=x.device, dtype=torch.float16)
    split_finish[(triton.cdiv(m * n, 256),)](
        p,
        down.activation_scale,
        down.scale,
        down.bias,
        y,
        None,
        None,
        None,
        m,
        n,
        4,
        True,
        True,
        True,
        256,
        False,
        False,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return y
