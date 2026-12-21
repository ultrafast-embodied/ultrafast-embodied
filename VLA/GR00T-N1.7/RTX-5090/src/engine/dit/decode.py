"""Action output: fused FP32 normalization/modulation and BF16 epilogues."""
import torch
import triton
import triton.language as tl


@triton.jit
def norm_mod(
    X,
    W,
    B,
    SCALE,
    SHIFT,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    EPS: tl.constexpr,
    WEIGHT: tl.constexpr,
    BIAS: tl.constexpr,
    D: tl.constexpr,
):
    r = tl.program_id(0)
    c = tl.arange(0, D)
    valid = c < N
    x = tl.load(X + r * N + c, valid, other=0.0).to(tl.float32)
    mean = tl.sum(x, 0) / N
    delta = tl.where(valid, x - mean, 0.0)
    var = tl.sum(delta * delta, 0) / N
    y = (x - mean) * tl.rsqrt(var + EPS)
    if WEIGHT:
        y = y * tl.load(W + c, valid, other=0.0).to(tl.float32)
    if BIAS:
        y = y + tl.load(B + c, valid, other=0.0).to(tl.float32)
    y = y * (1.0 + tl.load(SCALE + c, valid, other=0.0).to(tl.float32)) + tl.load(
        SHIFT + c, valid, other=0.0
    ).to(tl.float32)
    tl.store(Y + r * N + c, y.to(tl.bfloat16), valid)


@triton.jit
def finish(
    P,
    B,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    RELU: tl.constexpr,
    SKIP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = i < M * N
    row = i // N
    c = i % N
    v = tl.full((BLOCK,), 0.0, tl.float32)
    for split in tl.static_range(4):
        v = v + tl.load(P + split * M * N + i, ok, other=0.0)
    v = v.to(tl.bfloat16).to(tl.float32)
    if HAS_BIAS:
        v = (v + tl.load(B + c, ok, other=0.0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    if RELU:
        v = tl.maximum(v, 0.0)
    tl.store(Y + (row - SKIP) * N + c, v, ok & (row >= SKIP))


def project(x, w, b=None, relu=False, skip=0):
    from engine.common.split_gemm import split_main

    m = x.numel() // x.shape[-1]
    n, k = w.shape
    p = torch.empty((4, m, n), device=x.device, dtype=torch.float32)
    y = torch.empty((1, m - skip, n), device=x.device, dtype=torch.bfloat16)
    split_main[(triton.cdiv(m, 32), triton.cdiv(n, 64), 4)](
        x,
        w,
        p,
        m,
        n,
        k,
        *w.stride(),
        False,
        4,
        32,
        64,
        64,
        num_warps=4,
        num_stages=3,
        enable_fp_fusion=False
    )
    finish[(triton.cdiv(m * n, 256),)](
        p, b, y, m, n, b is not None, relu, skip, 256, num_warps=4, enable_fp_fusion=False
    )
    return y


@triton.jit
def finish_update(
    P, B, STRENGTH, A, TRACE, TIMES, STEP, T, IT: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr
):
    # Ordered split-K reduction, then the exact BF16 bias and Euler rounding points.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = i < 40 * N
    v = tl.full((BLOCK,), 0.0, tl.float32)
    for split in tl.static_range(4):
        v = v + tl.load(P + split * 40 * N + i, ok, other=0.0)
    v = (
        (v.to(tl.bfloat16).to(tl.float32) + tl.load(B + i % N, ok, other=0.0).to(tl.float32))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    strength = tl.load(STRENGTH + i, ok, other=0).to(tl.float32)
    x = tl.load(A + i, ok, other=0).to(tl.float32)
    delta = (0.25 * v).to(tl.bfloat16).to(tl.float32)
    delta = (delta * strength).to(tl.bfloat16).to(tl.float32)
    y = (x + delta).to(tl.bfloat16)
    tl.store(A + i, y, ok)
    tl.store(TRACE + IT * 40 * N + i, y, ok)
    if tl.program_id(0) == 0:
        tl.store(TIMES + IT, tl.load(T))
        tl.store(STEP, IT + 1)


def KO_KU(self, h, t, it):
    from engine.common.split_gemm import split_main

    self.mark("KO")
    # The state token has already contributed to all attention layers.
    # The remaining decoder is row-wise and consumes only the 40 action tokens.
    h = h[:, 1:]
    d = self.qdit
    norm = d.model.norm_out
    shift, scale = d.current_modulation[0, 32].chunk(2, 1)
    m = h.shape[1]
    n = h.shape[-1]
    x = torch.empty_like(h)
    w = getattr(norm, "weight", None)
    b = getattr(norm, "bias", None)
    norm_mod[(m,)](
        h,
        w,
        b,
        scale,
        shift,
        x,
        m,
        n,
        norm.eps,
        w is not None,
        b is not None,
        triton.next_power_of_2(n),
        num_warps=4,
        enable_fp_fusion=False,
    )
    x = project(x, *d.output)
    decoder = self.a.action_decoder
    x = project(x, decoder.layer1._selected_w, decoder.layer1._selected_b, True)
    w = decoder.layer2._selected_w
    n, k = w.shape
    p = torch.empty((4, m, n), device=x.device, dtype=torch.float32)
    split_main[(triton.cdiv(m, 16), triton.cdiv(n, 32), 4)](
        x,
        w,
        p,
        m,
        n,
        k,
        *w.stride(),
        False,
        4,
        16,
        32,
        64,
        num_warps=4,
        num_stages=3,
        enable_fp_fusion=False
    )
    self.mark("KU")
    finish_update[(triton.cdiv(m * n, 256),)](
        p,
        decoder.layer2._selected_b,
        self.vel_strength,
        self.actions,
        self.trace,
        self.times,
        self.step,
        t,
        it,
        n,
        256,
        num_warps=4,
        enable_fp_fusion=False,
    )
