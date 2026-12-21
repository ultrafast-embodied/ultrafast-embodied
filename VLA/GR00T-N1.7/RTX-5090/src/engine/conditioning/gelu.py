"""FP8 epilogue fusion; preserve existing rounding and quantization."""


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
def vl_up_gelu(
    X,
    W,
    XS,
    WS,
    BIAS,
    S,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    TANH: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    c = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(tl.cdiv(K, BK)):
        kk = i * BK + k
        a = tl.load(X + r[:, None] * K + kk[None, :], (r[:, None] < M) & (kk[None, :] < K), other=0.0)
        b = tl.load(W + c[None, :] * K + kk[:, None], (c[None, :] < N) & (kk[:, None] < K), other=0.0)
        acc = tl.dot(a, b, acc, max_num_imprecise_acc=0)
    v = (acc * (tl.load(XS) * tl.load(WS))).to(tl.float16).to(tl.float32)
    v = (v + tl.load(BIAS + c, c < N, other=0.0).to(tl.float32)[None, :]).to(tl.float16).to(tl.float32)
    if TANH:
        z = 0.5 * v * (1.0 + libdevice.tanh(0.7978845608028654 * (v + 0.044715 * (v * v * v))))
    else:
        z = v * 0.5 * (1.0 + libdevice.erf(v * 0.7071067811865476))
    z = z.to(tl.float16).to(tl.float32)
    q = tl.minimum(tl.maximum(fp8_scale(z, tl.load(S)), -448.0), 448.0).to(tl.float8e4nv)
    tl.store(Y + r[:, None] * N + c[None, :], q, (r[:, None] < M) & (c[None, :] < N))
