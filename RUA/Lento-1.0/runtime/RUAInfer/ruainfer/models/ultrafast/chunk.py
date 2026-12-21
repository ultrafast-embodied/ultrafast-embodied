# Copyright 2026 The RUAInfer Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Single-request Gated DeltaNet using the FLA WY factorization.

Reference: vLLM third_party/flash_linear_attention/ops/chunk.py, by the
vLLM contributors, Songlin Yang and Yu Zhang. Fixed 2 QK and 6 value heads
per GPU. The input is post-convolution, with FP32 inverse norms.
"""

import triton
import triton.language as tl

from .fused import GDN_BLOCK


@triton.jit
def _prepare(X, INV, G, B, W, U, KEYS, P, LAST, N: tl.constexpr, C: tl.constexpr):
    block = tl.program_id(0)
    h = tl.program_id(1)
    i = tl.arange(0, C)
    t = block * C + i
    d = tl.arange(0, 128)
    off = t[:, None] * 1280 + d[None, :]
    mask = t < N
    if LAST is not None:
        mask = t < tl.load(LAST)
    k = tl.load(X + off + 256 + (h // 3) * 128, mask[:, None], 0.0)
    inv = tl.load(INV + t * 4 + 2 + h // 3, mask, 0.0)
    k = (k * inv[:, None]).to(tl.bfloat16)
    beta = tl.load(B + t * 6 + h, mask, 0.0).to(tl.float32)
    decay = tl.load(G + t * 6 + h, mask, 1.0)
    # Keep log2 finite if a gate underflowed. A masked row has decay 1
    # and beta 0, so a partial final block leaves the carried state intact.
    g = tl.cumsum(tl.log2(tl.maximum(decay, 1e-35)), 0)
    dt = tl.exp2(tl.minimum(g[:, None] - g[None, :], 0.0))
    # Match the FLA WY factorization. Apply beta to the operands, not
    # to the inverse, and round each operand only at its BF16 dot boundary.
    kb = k * beta[:, None]
    kk = tl.dot(kb, tl.trans(k.to(tl.float32)))
    a = tl.where(i[:, None] > i[None, :], -dt * kk, 0.0)
    inv_l = (i[:, None] == i[None, :]).to(tl.float32)
    for j in range(C - 1):
        col = tl.sum(tl.where(i[None, :] == j, a, 0.0), 1)
        pivot = tl.sum(tl.where(i[:, None] == j, inv_l, 0.0), 0)
        inv_l += col[:, None] * pivot[None, :]
    v = tl.load(X + off + 512 + h * 128, mask[:, None], 0.0)
    transform = inv_l.to(tl.bfloat16)
    u = tl.dot(transform, (v * beta[:, None]).to(tl.bfloat16))
    w = tl.dot(transform, (kb * tl.exp2(g)[:, None]).to(tl.bfloat16))
    row = (block * 6 + h) * C + i
    dst = row[:, None] * 128 + d[None, :]
    tl.store(W + dst, w)
    tl.store(U + dst, u)
    tl.store(KEYS + dst, k)
    tl.store(P + row, g)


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
    RESET: tl.constexpr,
    C: tl.constexpr,
):
    h = tl.program_id(0)
    v = tl.program_id(1) * 16 + tl.arange(0, 16)
    d = tl.arange(0, 128)
    s = (h * 128 + v[None, :]) * 128 + d[:, None]
    if RESET:
        state = tl.zeros((128, 16), tl.float32)
    else:
        state = tl.load(STATE + s)
    # Only this stage is sequential over blocks. State stays FP32.
    for block in range(NB):
        row = (block * 6 + h) * C + tl.arange(0, C)
        w = tl.load(W + row[:, None] * 128 + d[None, :])
        k = tl.load(KEYS + row[:, None] * 128 + d[None, :])
        uv = row[:, None] * 128 + v[None, :]
        u = tl.load(U + uv)
        last = tl.load(P + (block * 6 + h + 1) * C - 1)
        decay = tl.exp2(last)
        prior = state.to(tl.bfloat16)
        tl.store(H + block * 6 * 128 * 128 + s, prior)
        delta = u - tl.dot(w, prior)
        tl.store(V + uv, delta)
        # The state update weights the FP32 value residual by decay.
        # Scaling K instead changes the BF16 operands and all later carries.
        update = (delta * tl.exp2(last - tl.load(P + row))[:, None]).to(tl.bfloat16)
        state = state * decay + tl.dot(tl.trans(k), update)
        if BANK is not None:
            # Checkpoints include the exact FP32 carry, before any decode.
            if (block + 1) % STRIDE == 0:
                slot = tl.load(OFFSET) + (block + 1) // STRIDE
                tl.store(BANK + slot * 6 * 128 * 128 + s, state)
    tl.store(STATE + s, state)


@triton.jit
def _emit(X, INV, P, H, V, OUT, N: tl.constexpr, C: tl.constexpr):
    block = tl.program_id(0)
    h = tl.program_id(1)
    i = tl.arange(0, C)
    t = block * C + i
    d = tl.arange(0, 128)
    row = (block * 6 + h) * C + i
    off = t[:, None] * 1280 + (h // 3) * 128 + d[None, :]
    q = tl.load(X + off, t[:, None] < N, 0.0)
    k = tl.load(X + off + 256, t[:, None] < N, 0.0)
    q = (q * tl.load(INV + t * 4 + h // 3, t < N, 0.0)[:, None]).to(tl.bfloat16)
    k = (k * tl.load(INV + t * 4 + 2 + h // 3, t < N, 0.0)[:, None]).to(tl.bfloat16)
    g = tl.load(P + row)
    dt = tl.exp2(tl.minimum(g[:, None] - g[None, :], 0.0))
    attn = tl.where(i[:, None] >= i[None, :], tl.dot(q, tl.trans(k)) * dt, 0.0)
    for part in tl.static_range(2):
        j = part * 64 + tl.arange(0, 64)
        hist = tl.load(H + ((block * 6 + h) * 128 + j[:, None]) * 128 + d[None, :])
        y = tl.dot(q, tl.trans(hist)) * tl.exp2(g)[:, None]
        val = tl.load(V + row[:, None] * 128 + j[None, :])
        y = y + tl.dot(attn.to(tl.bfloat16), val)
        tl.store(
            OUT + (t[:, None] * 6 + h) * 128 + j[None, :],
            y * 0.08838834764831845,
            t[:, None] < N,
        )


def chunk_delta(inv, x, decay, beta, state, out, reset, *, rolling=None, bank=None):
    """Evaluate one packed prompt or a continuation of a committed prefix."""
    import torch

    n = len(x)
    c = GDN_BLOCK
    if n < 1 or any(
        t.device != x.device
        or not t.is_contiguous()
        or t.shape != shape
        or t.dtype != dtype
        for t, shape, dtype in (
            (inv, (n, 4), torch.float32),
            (x, (n, 1280), torch.bfloat16),
            (decay, (n, 6), torch.float32),
            (beta, (n, 6), torch.float32),
            (state, (6, 128, 128), torch.float32),
            (out, (n, 6, 128), torch.bfloat16),
        )
    ):
        raise ValueError("Invalid GDN chunk layout")
    nb = triton.cdiv(n, c)
    w, u, k, v = torch.empty(
        (4, nb, 6, c, 128), dtype=x.dtype, device=x.device
    ).unbind()
    g = torch.empty((nb, 6, c), dtype=torch.float32, device=x.device)
    hist = torch.empty((nb, 6, 128, 128), dtype=x.dtype, device=x.device)
    last, slot, stride = (
        (rolling["last"], rolling["slot"], rolling["block"] // c)
        if rolling is not None
        else (None, None, 1)
    )
    _prepare[(nb, 6)](x, inv, decay, beta, w, u, k, g, last, n, c, num_warps=4)
    _advance[(6, 8)](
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
        reset,
        c,
        num_warps=2,
        num_stages=2,
    )
    _emit[(nb, 6)](x, inv, g, hist, v, out, n, c, num_warps=4)
