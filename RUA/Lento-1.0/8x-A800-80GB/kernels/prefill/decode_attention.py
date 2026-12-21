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

# Copyright contributors to the vLLM project

"""Contiguous BF16 specialization of vLLM v1 triton_unified_attention.

Loaded only when capturing Molmo2. One request, four query heads per KV
head, no block table. Only the text suffix and decode queries are causal.
"""

import triton
import triton.language as tl


@triton.jit
def _direct20(
    Q,
    K,
    V,
    POS,
    PART,
    STATS,
    N: tl.constexpr,
    M: tl.constexpr,
    STYLE: tl.constexpr,
    ORDER: tl.constexpr,
):
    b = tl.program_id(0)
    if ORDER == 0:
        h = (b // 2) % 8 if N == 8 else b % 8
        tile = b // (16 if N == 8 else 8)
        qr = b % 2 if N == 8 else 0
    elif ORDER == 1:
        h = b % 8
        tile = (b // 8) % 16
        qr = b // 128
    else:
        h = (b // 16) % 8
        tile = b % 16
        qr = b // 128
    r = tl.arange(0, 16) + qr * 16
    row = r // 4
    col = tl.arange(0, 128)
    base = tl.load(POS).to(tl.int32)
    end = base + tl.minimum(qr * 4 + 4, N)
    offset = row * 32 + h * 4 + r % 4
    q = tl.load(Q + (offset[:, None] % (N * 32)) * 128 + col[None, :])
    idx = tile * 64 + tl.arange(0, 64)
    ptr = (idx[:, None] * 8 + h) * 128 + col[None, :]
    if STYLE == 0:
        k = tl.load(K + ptr, idx[:, None] < end, 0.0)
        v = tl.load(V + ptr, idx[:, None] < end, 0.0)
    elif STYLE == 1:
        k = tl.where(idx[:, None] < end, tl.load(K + ptr), 0.0).to(tl.bfloat16)
        v = tl.where(idx[:, None] < end, tl.load(V + ptr), 0.0).to(tl.bfloat16)
    else:
        if tile < 11:
            k = tl.load(K + ptr)
            v = tl.load(V + ptr)
        else:
            k = tl.load(K + ptr, idx[:, None] < end, 0.0)
            v = tl.load(V + ptr, idx[:, None] < end, 0.0)
    logits = tl.dot(q, tl.trans(k)) * 0.08838834764831845
    scores = tl.where(idx[None, :] <= base + row[:, None], logits, -float("inf"))
    maximum = tl.max(scores, 1)
    safe = tl.where(maximum == -float("inf"), 0.0, maximum)
    p = tl.exp(scores - safe[:, None])
    mass = tl.sum(p, 1)
    acc = tl.dot(p.to(tl.bfloat16), v)
    j = tile * N * 32 + offset
    tl.store(PART + j[:, None] * 128 + col[None, :], acc, row[:, None] < N)
    tl.store(STATS + 2 * j, maximum, row < N)
    tl.store(STATS + 2 * j + 1, mass, row < N)


@triton.jit
def _merge(PART, STATS, Y, HEADS: tl.constexpr, S: tl.constexpr, D: tl.constexpr):
    i = tl.program_id(0) % HEADS
    chunk = tl.program_id(0) // HEADS
    ix = tl.arange(0, S) * HEADS + i
    d = tl.arange(0, D) + chunk * D
    maximum = tl.load(STATS + ix * 2)
    w = tl.exp(maximum - tl.max(maximum, 0))
    total = tl.sum(w * tl.load(STATS + ix * 2 + 1), 0)
    values = tl.load(PART + ix[:, None] * 128 + d[None, :])
    tl.store(Y + i * 128 + d, tl.sum(values * w[:, None], 0) / total)


def attend(q, k, v, pos, cfg):
    """Run grouped causal attention against the live, contiguous KV prefix."""
    import torch

    n = len(q)
    if not (
        q.shape == (n, 32, 128)
        and k.shape == v.shape == (len(k), 8, 128)
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and pos.shape == (n,)
        and pos.dtype == torch.long
        and q.is_contiguous()
        and k.is_contiguous()
        and v.is_contiguous()
    ):
        raise ValueError("Invalid Molmo2 attention layout")
    y = torch.empty_like(q)
    assert n in (1, 2, 8) and len(k) == 1024
    style, order, w, d, mw = cfg
    part = torch.empty(16, n, 32, 128, device=q.device, dtype=torch.float32)
    stats = torch.empty(16, n, 32, 2, device=q.device, dtype=torch.float32)
    _direct20[(256 if n == 8 else 128,)](
        q, k, v, pos, part, stats, n, 16, style, order, num_warps=w, num_stages=2
    )
    _merge[(n * 32 * (128 // d),)](part, stats, y, n * 32, 16, d, num_warps=mw)
    return y
