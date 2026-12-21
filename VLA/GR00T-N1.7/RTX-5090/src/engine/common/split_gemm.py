"""More parallel K partitions for small-M self-written GEMMs; FP32 partials."""
import torch, triton
import triton.language as tl


@triton.jit
def split_main(
    X,
    W,
    P,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    FP8: tl.constexpr,
    SPLITS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    c = tl.program_id(1) * BN + tl.arange(0, BN)
    s = tl.program_id(2)
    lane = tl.arange(0, BK)
    steps = tl.cdiv(K, BK * SPLITS)
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(steps):
        k = (s * steps + i) * BK + lane
        a = tl.load(X + r[:, None] * K + k[None, :], (r[:, None] < M) & (k[None, :] < K), other=0.0)
        b = tl.load(
            W + c[None, :] * S0 + k[:, None] * S1, (c[None, :] < N) & (k[:, None] < K), other=0.0
        )
        if FP8:
            acc = tl.dot(a, b, acc, max_num_imprecise_acc=0)
        else:
            acc = tl.dot(a, b, acc, input_precision="ieee")
    tl.store(P + s * M * N + r[:, None] * N + c[None, :], acc, (r[:, None] < M) & (c[None, :] < N))


@triton.jit
def split_finish(
    P,
    XS,
    WS,
    BIAS,
    Y,
    R,
    DS,
    MAP,
    M: tl.constexpr,
    N: tl.constexpr,
    SPLITS: tl.constexpr,
    FP8: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    ROUND: tl.constexpr,
    B: tl.constexpr,
    RES: tl.constexpr,
    DEEP: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    ok = i < M * N
    v = tl.full((B,), 0.0, tl.float32)
    for s in tl.static_range(SPLITS):
        v = v + tl.load(P + s * M * N + i, ok, other=0.0)
    if FP8:
        v = v * (tl.load(XS) * tl.load(WS))
    if ROUND:
        v = v.to(Y.dtype.element_ty).to(tl.float32)
    if HAS_BIAS:
        v = v + tl.load(BIAS + i % N, ok, other=0.0).to(tl.float32)
    if RES:
        v = (
            (v.to(Y.dtype.element_ty).to(tl.float32) + tl.load(R + i, ok, other=0.0).to(tl.float32))
            .to(Y.dtype.element_ty)
            .to(tl.float32)
        )
    if DEEP:
        index = tl.load(MAP + i // N, ok, other=-1)
        v = v + tl.load(DS + index * N + i % N, ok & (index >= 0), other=0.0).to(tl.float32)
    tl.store(Y + i, v, ok)


def run(
    x,
    w,
    xs=None,
    ws=None,
    bias=None,
    m=None,
    round_before_bias=False,
    splits=4,
    residual=None,
    deepstack=None,
    token_map=None,
):
    fp8 = x.dtype == torch.float8_e4m3fn
    k = x.shape[-1]
    m = x.numel() // k if m is None else m
    n = w.shape[0]
    dtype = torch.float16 if fp8 else x.dtype
    out = torch.empty((m, n), device=x.device, dtype=dtype)
    p = torch.empty((splits, m, n), device=x.device, dtype=torch.float32)
    bm = 32 if fp8 else 16
    split_main[(triton.cdiv(m, bm), triton.cdiv(n, 64), splits)](
        x,
        w,
        p,
        m,
        n,
        k,
        *w.stride(),
        fp8,
        splits,
        bm,
        64,
        64,
        num_warps=4,
        num_stages=3,
        enable_fp_fusion=False
    )
    split_finish[(triton.cdiv(m * n, 256),)](
        p,
        xs,
        ws,
        bias,
        out,
        residual,
        deepstack,
        token_map,
        m,
        n,
        splits,
        fp8,
        bias is not None,
        round_before_bias,
        256,
        residual is not None,
        deepstack is not None,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out
