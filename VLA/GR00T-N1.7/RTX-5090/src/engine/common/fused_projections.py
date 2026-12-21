"""Pointwise projection boundaries preserving FP16/BF16 rounding."""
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
def _fp8_input(X, S, Q, N: tl.constexpr, P: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(X + i, i < N, other=0).to(tl.float32)
    y = tl.minimum(tl.maximum(fp8_scale(x, tl.load(S)), -448.0), 448.0)
    tl.store(Q + i, y.to(tl.float8e4nv), i < P)


@triton.jit
def _output(
    X,
    G,
    W,
    BIAS,
    Y,
    N: tl.constexpr,
    C: tl.constexpr,
    FP4: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    v = tl.load(X + i, i < N, other=0)
    if FP4:
        v = v * tl.load(G)
        v = v * tl.load(W)
        v = v.to(tl.bfloat16).to(tl.float32)
    else:
        v = v.to(tl.float16).to(tl.float32)
    if HAS_BIAS:
        bias = tl.load(BIAS + i % C, i < N, other=0).to(tl.float32)
        v = v + bias
    tl.store(Y + i, v, i < N)


def fp8_input(x, scale):
    m, k = x.shape
    p = triton.cdiv(m, 16) * 16
    q = torch.empty((p, k), device=x.device, dtype=torch.float8_e4m3fn)
    _fp8_input[(triton.cdiv(p * k, 256),)](
        x.contiguous(), scale, q, m * k, p * k, 256, num_warps=4, enable_fp_fusion=False
    )
    return q


def output(x, m, bias, g=None, w=None):
    fp4 = g is not None
    out = torch.empty((m, x.shape[1]), device=x.device, dtype=torch.bfloat16 if fp4 else torch.float16)
    _output[(triton.cdiv(out.numel(), 256),)](
        x,
        g,
        w,
        bias,
        out,
        out.numel(),
        x.shape[1],
        fp4,
        bias is not None,
        256,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _swiglu_input(G, U, S, Q, N: tl.constexpr, P: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    g = tl.load(G + i, i < N, other=0).to(tl.float32)
    u = tl.load(U + i, i < N, other=0).to(tl.float32)
    # PyTorch half SiLU uses opmath float then rounds to half.
    a = tl.div_rn(g, 1.0 + libdevice.exp(-g)).to(tl.float16).to(tl.float32)
    v = (a * u).to(tl.float16).to(tl.float32)
    y = tl.minimum(tl.maximum(fp8_scale(v, tl.load(S)), -448.0), 448.0)
    tl.store(Q + i, y.to(tl.float8e4nv), i < P)


def swiglu_input(g, u, scale):
    m, k = g.shape
    p = triton.cdiv(m, 16) * 16
    q = torch.empty((p, k), device=g.device, dtype=torch.float8_e4m3fn)
    _swiglu_input[(triton.cdiv(p * k, 256),)](
        g, u, scale, q, m * k, p * k, 256, num_warps=4, enable_fp_fusion=False
    )
    return q
