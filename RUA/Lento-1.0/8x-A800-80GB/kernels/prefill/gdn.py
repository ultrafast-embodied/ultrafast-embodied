# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The RUAInfer Authors.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# Adapted from the FLA chunk and solve_tril kernels distributed with vLLM.
# The original MIT-licensed source includes the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

"""Qwen GDN for rolling TP8 Planner prompts.

Apply the FLA WY factors in 64-row tiles. A replay may end a cacheable
segment halfway through a tile. Mask its unused rows and restart the next
tile at the boundary, keeping the FP32 carry live in the same CUDA graph.
Projection, full attention, and convolution still use contiguous token IDs.
"""

import triton
import triton.language as tl

from ruainfer.models.ultrafast.fused import GDN_BLOCK


@triton.jit
def _norm(X, INV, N: tl.constexpr):
    t = tl.program_id(0) * 16 + tl.arange(0, 16)
    h = tl.program_id(1)
    d = tl.arange(0, 128)
    f = tl.load(X + t[:, None] * 1280 + h * 128 + d[None, :], t[:, None] < N, 0.0).to(
        tl.float32
    )
    val = 1.0 / tl.sqrt(tl.sum(f * f, 1) + 1.0e-6)
    tl.store(INV + t * 4 + h, val, t < N)


# Adapted from FLA solve_tril, fixed 64-row tiles with four diagonal blocks.
@triton.jit
def _diag(A):
    i = tl.arange(0, 16)
    inv = -tl.load(A + i[:, None] * 64 + i[None, :])
    for j in range(2, 16):
        coeff = -tl.load(A + j * 64 + i)
        row = coeff + tl.sum(coeff[:, None] * inv, 0)
        inv = tl.where((i == j)[:, None], row, inv)
    return inv + (i[:, None] == i[None, :]).to(tl.float32)


@triton.jit
def _mul(a, b):
    return tl.dot(a, b, input_precision="ieee")


@triton.jit
def _inverse(A, T):
    start = tl.program_id(0) * 4096
    i = tl.arange(0, 16)
    off = start + i[:, None] * 64 + i[None, :]
    x0 = _diag(A + start)
    x1 = _diag(A + start + 1040)
    x2 = _diag(A + start + 2080)
    x3 = _diag(A + start + 3120)
    a10 = tl.load(A + off + 1024)
    a20 = tl.load(A + off + 2048)
    a21 = tl.load(A + off + 2064)
    a30 = tl.load(A + off + 3072)
    a31 = tl.load(A + off + 3088)
    a32 = tl.load(A + off + 3104)
    x10 = -_mul(_mul(x1, a10), x0)
    x21 = -_mul(_mul(x2, a21), x1)
    x32 = -_mul(_mul(x3, a32), x2)
    x20 = -_mul(x2, _mul(a20, x0) + _mul(a21, x10))
    x31 = -_mul(x3, _mul(a31, x1) + _mul(a32, x21))
    x30 = -_mul(x3, _mul(a30, x0) + _mul(a31, x10) + _mul(a32, x20))
    tl.store(T + off, x0)
    tl.store(T + off + 1040, x1)
    tl.store(T + off + 2080, x2)
    tl.store(T + off + 3120, x3)
    tl.store(T + off + 1024, x10)
    tl.store(T + off + 2048, x20)
    tl.store(T + off + 2064, x21)
    tl.store(T + off + 3072, x30)
    tl.store(T + off + 3088, x31)
    tl.store(T + off + 3104, x32)


@triton.jit
def _positions(block, i, CUT, N: tl.constexpr):
    cut = tl.load(CUT)
    # Both local cache hits and the official boundary are multiples of 32.
    # Each real row belongs to one tile, including after the half tile.
    start = block * 64
    split = (cut > 0) & (cut % 64 == 32)
    after = split & (start > cut)
    t = start + i - tl.where(after, 32, 0)
    valid = (t < N) & (~split | after | (t < cut))
    return t, valid


@triton.jit
def _prepare(
    X,
    INV,
    PROJ,
    A_LOG,
    BIAS,
    A,
    BETAS,
    KEYS,
    P,
    LAST,
    CUT,
    N: tl.constexpr,
    C: tl.constexpr,
):
    block = tl.program_id(0)
    h = tl.program_id(1)
    i = tl.arange(0, C)
    t, valid = _positions(block, i, CUT, N)
    d = tl.arange(0, 128)
    off = t[:, None] * 1280 + d[None, :]
    mask = valid & (t < tl.load(LAST))
    k = tl.load(X + off + 256 + (h // 3) * 128, mask[:, None], 0.0)
    inv = tl.load(INV + t * 4 + 2 + h // 3, mask, 0.0)
    k = (k * inv[:, None]).to(tl.bfloat16)
    # Qwen3.5 FLA prefill accumulates log gates, without a trip
    # through exp and log. Invalid tail rows are identity updates.
    z = tl.load(PROJ + t * 2112 + 2054 + h, mask, 0.0).to(tl.float32)
    z += tl.load(BIAS + h)
    scale = -tl.exp(tl.load(A_LOG + h))
    softplus = tl.maximum(z, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(z)))
    lg = tl.where(mask, scale * tl.where(z <= 20.0, softplus, z), 0.0)
    b = tl.load(PROJ + t * 2112 + 2048 + h, mask, 0.0).to(tl.float32)
    beta = tl.where(mask, tl.sigmoid(b), 0.0)
    g = tl.cumsum(lg, 0)
    # FLA loads g at the last real row. A prefix sum over a padded
    # zero tail need not have the same FP32 rounding at row 63.
    end = tl.sum(mask.to(tl.int32), 0) - 1
    tail = tl.sum(tl.where(i == end, g, 0.0), 0)
    g = tl.where(mask, g, tail)
    dt = tl.exp(tl.minimum(g[:, None] - g[None, :], 0.0))
    # Match the FLA WY factorization. Apply beta to the operands, not
    # to the inverse, and round each operand only at its BF16 dot boundary.
    kb = k * beta[:, None]
    kk = tl.dot(kb, tl.trans(k.to(tl.float32)))
    a = tl.where(i[:, None] > i[None, :], dt * kk, 0.0)
    row = (block * 6 + h) * C + i
    tl.store(A + row[:, None] * C + i[None, :], a)
    tl.store(KEYS + row[:, None] * 128 + d[None, :], k)
    tl.store(P + row, g)
    tl.store(BETAS + row, beta)


@triton.jit
def _wy(X, KEYS, P, BETAS, T, W, U, CUT, N: tl.constexpr):
    block = tl.program_id(0)
    h = tl.program_id(1)
    i = tl.arange(0, 64)
    d = tl.arange(0, 128)
    t, _ = _positions(block, i, CUT, N)
    row = (block * 6 + h) * 64 + i
    dst = row[:, None] * 128 + d[None, :]
    k = tl.load(KEYS + dst)
    g = tl.load(P + row)
    beta = tl.load(BETAS + row)
    v = tl.load(
        X + t[:, None] * 1280 + 512 + h * 128 + d[None, :], (t < N)[:, None], 0.0
    )
    transform = tl.load(T + row[:, None] * 64 + i[None, :])
    u = tl.dot(transform, (v * beta[:, None]).to(tl.bfloat16))
    w = tl.dot(transform, (k * beta[:, None] * tl.exp(g)[:, None]).to(tl.bfloat16))
    tl.store(W + dst, w)
    tl.store(U + dst, u)


@triton.jit
def _advance(
    W,
    U,
    KEYS,
    P,
    STATE,
    H,
    V,
    BANK,
    OFFSET,
    STRIDE: tl.constexpr,
    NB: tl.constexpr,
    C: tl.constexpr,
    VEC: tl.constexpr,
):
    h = tl.program_id(0)
    v = tl.program_id(1) * VEC + tl.arange(0, VEC)
    d = tl.arange(0, 64)
    s = (h * 128 + v[:, None]) * 128 + d[None, :]
    lo = tl.load(STATE + s)
    hi = tl.load(STATE + s + 64)
    # Only this stage is sequential over blocks. State stays FP32.
    for block in range(NB):
        row = (block * 6 + h) * C + tl.arange(0, C)
        cols = row[:, None] * 128 + d[None, :]
        w0 = tl.load(W + cols)
        w1 = tl.load(W + cols + 64)
        k0 = tl.load(KEYS + cols)
        k1 = tl.load(KEYS + cols + 64)
        uv = row[:, None] * 128 + v[None, :]
        u = tl.load(U + uv)
        last = tl.load(P + (block * 6 + h + 1) * C - 1)
        decay = tl.exp(last)
        base = H + block * 6 * 128 * 128 + s
        tl.store(base, lo.to(tl.bfloat16))
        tl.store(base + 64, hi.to(tl.bfloat16))
        prior = tl.dot(w0, tl.trans(lo).to(tl.bfloat16))
        prior += tl.dot(w1, tl.trans(hi).to(tl.bfloat16))
        delta = u - prior
        tl.store(V + uv, delta)
        # The state update weights the FP32 value residual by decay.
        # Scaling K instead changes the BF16 operands and all later carries.
        update = (delta * tl.exp(last - tl.load(P + row))[:, None]).to(tl.bfloat16)
        lo = lo * decay + tl.trans(tl.dot(tl.trans(k0), update))
        hi = hi * decay + tl.trans(tl.dot(tl.trans(k1), update))
        # Checkpoints include the exact FP32 carry, before any decode.
        if (block + 1) % STRIDE == 0:
            slot = tl.load(OFFSET) + (block + 1) // STRIDE
            dest = BANK + slot * 6 * 128 * 128 + s
            tl.store(dest, lo)
            tl.store(dest + 64, hi)
    tl.store(STATE + s, lo)
    tl.store(STATE + s + 64, hi)


@triton.jit
def _emit(X, INV, P, H, V, OUT, CUT, N: tl.constexpr, C: tl.constexpr):
    block = tl.program_id(0)
    h = tl.program_id(1)
    i = tl.arange(0, C)
    t, valid = _positions(block, i, CUT, N)
    d = tl.arange(0, 128)
    row = (block * 6 + h) * C + i
    off = t[:, None] * 1280 + (h // 3) * 128 + d[None, :]
    q = tl.load(X + off, t[:, None] < N, 0.0)
    k = tl.load(X + off + 256, t[:, None] < N, 0.0)
    q = (q * tl.load(INV + t * 4 + h // 3, t < N, 0.0)[:, None]).to(tl.bfloat16)
    k = (k * tl.load(INV + t * 4 + 2 + h // 3, t < N, 0.0)[:, None]).to(tl.bfloat16)
    g = tl.load(P + row)
    dt = tl.exp(tl.minimum(g[:, None] - g[None, :], 0.0))
    attn = tl.where(i[:, None] >= i[None, :], tl.dot(q, tl.trans(k)) * dt, 0.0)
    for part in tl.static_range(2):
        j = part * 64 + tl.arange(0, 64)
        hist = tl.load(H + ((block * 6 + h) * 128 + j[:, None]) * 128 + d[None, :])
        y = tl.dot(q, tl.trans(hist)) * tl.exp(g)[:, None]
        val = tl.load(V + row[:, None] * 128 + j[None, :])
        scale = 0.08838834764831845
        y = y * scale + tl.dot(attn.to(tl.bfloat16), val) * scale
        tl.store(
            OUT + (t[:, None] * 6 + h) * 128 + j[None, :],
            y,
            valid[:, None],
        )


def rolling_delta(
    inv, x, proj, a_log, bias, state, out, rolling, bank, vec=16, warps=2, stages=2
):
    """Update one suffix. Slot, cut and real length are device scalars."""
    import torch

    n = len(x)
    c = GDN_BLOCK
    block = rolling["block"]
    last, slot, cut = rolling["last"], rolling["slot"], rolling["gdn_cut"]
    if (
        n < 1
        or block != 256
        or n % block
        or any(
            t.device != x.device
            or not t.is_contiguous()
            or t.shape != shape
            or t.dtype != dtype
            for t, shape, dtype in (
                (inv, (n, 4), torch.float32),
                (x, (n, 1280), torch.bfloat16),
                (proj, (n, 2112), torch.bfloat16),
                (a_log, (6,), torch.float32),
                (bias, (6,), torch.float32),
                (state, (6, 128, 128), torch.float32),
                (bank, (len(bank), 6, 128, 128), torch.float32),
                (out, (n, 6, 128), torch.bfloat16),
                (last, (1,), torch.int64),
                (slot, (1,), torch.int64),
                (cut, (1,), torch.int64),
            )
        )
    ):
        raise ValueError("Invalid rolling GDN layout")
    # Reserve one additional tile for a split. Entirely masked tiles are
    # identity updates. Only checkpoints through the split are reusable.
    nb = n // c + 1
    stride = block // c
    w, u, k, v = torch.empty(
        (4, nb, 6, c, 128), dtype=x.dtype, device=x.device
    ).unbind()
    g = torch.empty((nb, 6, c), dtype=torch.float32, device=x.device)
    hist = torch.empty((nb, 6, 128, 128), dtype=x.dtype, device=x.device)
    a = torch.empty((nb, 6, c, c), dtype=torch.float32, device=x.device)
    transform = torch.zeros_like(a, dtype=x.dtype)
    betas = torch.empty_like(g)
    _norm[(n // 16, 4)](x, inv, n, num_warps=4, num_stages=2)
    _prepare[(nb, 6)](
        x, inv, proj, a_log, bias, a, betas, k, g, last, cut, n, c, num_warps=4
    )
    _inverse[(nb * 6,)](a, transform, num_warps=4)
    _wy[(nb, 6)](x, k, g, betas, transform, w, u, cut, n, num_warps=4)
    _advance[(6, 128 // vec)](
        w,
        u,
        k,
        g,
        state,
        hist,
        v,
        bank,
        slot,
        stride,
        nb,
        c,
        vec,
        num_warps=warps,
        num_stages=stages,
    )
    _emit[(nb, 6)](x, inv, g, hist, v, out, cut, n, c, num_warps=4)
