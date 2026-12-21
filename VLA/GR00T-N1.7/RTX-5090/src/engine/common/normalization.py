"""Residual/normalization/FP8 input and activation boundaries for fixed recipe."""

import torch

import triton
import triton.language as tl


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
def norm_input(
    X,
    R,
    W,
    B,
    S,
    Q,
    Y,
    M: tl.constexpr,
    C: tl.constexpr,
    EPS: tl.constexpr,
    RMS: tl.constexpr,
    ADD: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    D: tl.constexpr,
):
    row = tl.program_id(0)
    c = tl.arange(0, D)
    ok = (row < M) & (c < C)
    x = tl.load(X + row * C + c, ok, other=0).to(tl.float32)
    if ADD:
        x = (x + tl.load(R + row * C + c, ok, other=0).to(tl.float32)).to(tl.float16).to(tl.float32)
    if ADD:
        tl.store(Y + row * C + c, x, ok)
    if RMS:
        v = tl.sum(x * x, 0) / C
        z = (x * tl.rsqrt(v + EPS)).to(tl.float16).to(tl.float32)
    else:
        mean = tl.sum(x, 0) / C
        delta = tl.where(c < C, x - mean, 0.0)
        var = tl.sum(delta * delta, 0) / C
        z = (x - mean) * tl.rsqrt(var + EPS)
    z = z * tl.load(W + c, c < C, other=0).to(tl.float32)
    if HAS_BIAS:
        z = z + tl.load(B + c, c < C, other=0).to(tl.float32)
    z = z.to(tl.float16).to(tl.float32)
    z = tl.minimum(tl.maximum(fp8_scale(z, tl.load(S)), -448.0), 448.0)
    tl.store(Q + row * C + c, z.to(tl.float8e4nv), c < C)


def normalized(x, norm, scale, residual=None, rms=False):
    c = x.shape[-1]
    m = x.numel() // c
    p = triton.cdiv(m, 16) * 16
    y = torch.empty_like(x) if residual is not None else x
    q = torch.empty((p, c), device=x.device, dtype=torch.float8_e4m3fn)
    bias = getattr(norm, "bias", None)
    eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))
    norm_input[(p,)](
        x,
        residual,
        norm.weight,
        bias,
        scale,
        q,
        y,
        m,
        c,
        eps,
        rms,
        residual is not None,
        bias is not None,
        triton.next_power_of_2(c),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return y, q


def prepare(owner):
    for b in owner.v.blocks:
        name = b.mlp.act_fn.__class__.__name__
        assert "GELU" in name, name
        b._gelu_tanh = (
            name in ("PytorchGELUTanh", "NewGELUActivation", "FastGELUActivation")
            or getattr(b.mlp.act_fn, "approximate", None) == "tanh"
        )
