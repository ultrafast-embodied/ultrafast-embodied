# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# Adapted from flash-linear-attention via vLLM fused_sigmoid_gating.py.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang


"""BF16 Qwen Gated DeltaNet decode for one TP8 request.

Each CTA owns a disjoint set of value rows. It reads the selected carry
once before overwriting any speculative slot. Slot 0 is the prefill carry,
slots 1..8 are the states after the anchor and each of seven drafts.
"""

import triton
import triton.language as tl


@triton.jit
def _recur(X, P, A_LOG, BIAS, STATE, SLOTS, Y, scale, N: tl.constexpr):
    v = tl.program_id(0) * 32 + tl.arange(0, 32)
    h = tl.program_id(1)
    k = tl.arange(0, 128)
    off = (h * 128 + v[:, None]) * 128 + k[None, :]
    # The GPU commit kernel publishes the accepted length in state[26].
    slot = tl.load(SLOTS + 26) if SLOTS is not None else 0
    state = tl.load(STATE + slot * (6 * 128 * 128) + off)
    for t in range(N):
        x = X + t * 1280
        q = tl.load(x + (h // 3) * 128 + k).to(tl.float32)
        key = tl.load(x + 256 + (h // 3) * 128 + k).to(tl.float32)
        value = tl.load(x + 512 + h * 128 + v).to(tl.float32)
        b = tl.load(P + t * 2060 + 2048 + h).to(tl.float32)
        a = tl.load(P + t * 2060 + 2054 + h).to(tl.float32) + tl.load(BIAS + h)
        gate = -tl.exp(tl.load(A_LOG + h)) * tl.where(
            a <= 20.0, tl.log(1.0 + tl.exp(a)), a
        )
        # Normalize before either dot product. Moving the factors outside
        # the reductions changes the FP32 carry and can flip BF16 logits.
        q *= tl.rsqrt(tl.sum(q * q, 0) + 1e-6)
        key *= tl.rsqrt(tl.sum(key * key, 0) + 1e-6)
        q *= scale
        state *= tl.exp(gate)
        delta = (value - tl.sum(state * key[None, :], 1)) * tl.sigmoid(b)
        state += delta[:, None] * key[None, :]
        tl.store(Y + (t * 6 + h) * 128 + v, tl.sum(state * q[None, :], 1))
        dest = t + 1 if SLOTS is not None else 0
        tl.store(STATE + dest * (6 * 128 * 128) + off, state)


def recurrent(mixed, projection, a_log, bias, state, slots, y):
    """Use identical gate arithmetic for a single step and verification."""
    import torch

    n = 8 if slots is not None else 1
    state_shape = (9, 6, 128, 128) if slots is not None else (6, 128, 128)
    tensors = (
        (mixed, (n, 1280), torch.bfloat16),
        (projection, (n, 2060), torch.bfloat16),
        (a_log, (6,), torch.float32),
        (bias, (6,), torch.float32),
        (state, state_shape, torch.float32),
        (y, (n, 6, 128), torch.bfloat16),
    )
    if any(
        t.shape != shape
        or t.dtype != dtype
        or not t.is_contiguous()
        or t.device != mixed.device
        for t, shape, dtype in tensors
    ):
        raise ValueError("Invalid Qwen GDN decode layout")
    if slots is not None and (
        slots.dtype != torch.int32
        or slots.ndim != 1
        or slots.numel() < 27
        or not slots.is_contiguous()
        or slots.device != mixed.device
    ):
        raise ValueError("Invalid Qwen GDN commit buffer")
    _recur[(4, 6)](
        mixed,
        projection,
        a_log,
        bias,
        state,
        slots,
        y,
        128**-0.5,
        len(mixed),
        num_warps=4,
        num_stages=3,
    )
