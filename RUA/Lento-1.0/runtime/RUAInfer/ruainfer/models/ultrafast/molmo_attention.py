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
def _causal(
    Q, K, V, POS, Y, PART, STATS, N: tl.constexpr, M: tl.constexpr, SPLIT: tl.constexpr
):
    head = tl.program_id(1)
    m = tl.program_id(0) * M + tl.arange(0, M)
    row = m // 4
    d = tl.arange(0, 128)
    offset = row * 32 + head * 4 + m % 4
    q = tl.load(Q + offset[:, None] * 128 + d[None, :], row[:, None] < N, 0.0)
    start = tl.load(POS).to(tl.int32)
    # Each decode CTA handles a disjoint stripe. No future or stale value
    # may enter the dot product, even if its cached representation is NaN.
    end = start + tl.minimum((tl.program_id(0) + 1) * (M // 4), N)
    lo = tl.program_id(2) if SPLIT else 0
    hi = lo + 1 if SPLIT else tl.cdiv(end, 64)
    maximum = tl.full((M,), -float("inf"), tl.float32)
    denom = tl.full((M,), 0.0, tl.float32)
    acc = tl.full((M, 128), 0.0, tl.float32)
    for tile in range(lo, hi):
        t = tile * 64 + tl.arange(0, 64)
        kv = (t[:, None] * 8 + head) * 128 + d[None, :]
        k = tl.load(K + kv, t[:, None] < end, 0.0)
        v = tl.load(V + kv, t[:, None] < end, 0.0)
        scores = tl.dot(q, tl.trans(k)) * 0.08838834764831845
        scores = tl.where(t[None, :] <= start + row[:, None], scores, -float("inf"))
        new = tl.maximum(maximum, tl.max(scores, 1))
        safe = tl.where(new == -float("inf"), 0.0, new)
        alpha = tl.exp(maximum - safe)
        p = tl.exp(scores - safe[:, None])
        denom = denom * alpha + tl.sum(p, 1)
        acc = tl.dot(p.to(tl.bfloat16), v, acc * alpha[:, None])
        maximum = new
    if SPLIT:
        ix = lo * N * 32 + offset
        tl.store(PART + ix[:, None] * 128 + d[None, :], acc, row[:, None] < N)
        tl.store(STATS + ix * 2, maximum, row < N)
        tl.store(STATS + ix * 2 + 1, denom, row < N)
    else:
        tl.store(
            Y + offset[:, None] * 128 + d[None, :],
            acc / denom[:, None],
            row[:, None] < N,
        )


@triton.jit
def _merge(PART, STATS, Y, HEADS: tl.constexpr, S: tl.constexpr):
    i = tl.program_id(0)
    ix = tl.arange(0, S) * HEADS + i
    d = tl.arange(0, 128)
    maximum = tl.load(STATS + ix * 2)
    w = tl.exp(maximum - tl.max(maximum, 0))
    total = tl.sum(w * tl.load(STATS + ix * 2 + 1), 0)
    values = tl.load(PART + ix[:, None] * 128 + d[None, :])
    tl.store(Y + i * 128 + d, tl.sum(values * w[:, None], 0) / total)


def attend(q, k, v, pos):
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
    split = n <= 8
    segments = triton.next_power_of_2(triton.cdiv(len(k), 64)) if split else 1
    m = 32 if n > 4 else 16
    part = stats = None
    if split:
        part = torch.empty(segments, n, 32, 128, device=q.device, dtype=torch.float32)
        stats = torch.empty(segments, n, 32, 2, device=q.device, dtype=torch.float32)
    _causal[(triton.cdiv(n * 4, m), 8, segments)](
        q, k, v, pos, y, part, stats, n, m, split, num_warps=2 if split else 4
    )
    if split:
        _merge[(n * 32,)](part, stats, y, n * 32, segments, num_warps=2)
    return y
