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

"""Fixed-shape CUDA operations for TP8 Lento and single-GPU Molmo2."""

from .graphs import ptr

GDN_BLOCK = 64


def residual_norm(r, x, w, skip=None):
    """Return the rounded residual and RMS-normalized input of the next projection."""
    import torch

    n, d = x.shape
    if not (
        x.is_contiguous()
        and w.is_contiguous()
        and x.dtype == torch.bfloat16
        and w.numel() == d
        and (
            (d == 5120 and w.dtype == torch.float32)
            or (d == 4096 and w.dtype == torch.bfloat16)
        )
    ):
        raise ValueError("Invalid RMSNorm layout")
    if skip is not None and (
        skip.shape != x.shape or not skip.is_contiguous() or skip.dtype != x.dtype
    ):
        raise ValueError("Invalid residual")
    residual = x if skip is None else torch.empty_like(x)
    y = torch.empty_like(x)
    r.check(
        r.lib.rms_add(
            ptr(x),
            None if skip is None else ptr(skip),
            ptr(w),
            ptr(residual),
            ptr(y),
            n,
            d,
            r.handle,
        )
    )
    return residual, y


def rotary_norm(r, q, k, qw, kw, rope, *, cache=None, value=None, slots=None):
    """Fuse per-head normalization with 64-dim partial or 128-dim full RoPE."""
    import torch

    n = len(q)
    d = qw.numel()
    qh, kh, rot = (3, 1, 64) if d == 256 else (32, 8, 128)
    c, s = rope
    if not (
        d in (128, 256)
        and qw.is_contiguous()
        and kw.is_contiguous()
        and q.shape == (n, 1536 if d == 256 else 4096)
        and k.shape == (n, d * kh)
        and q.stride() == ((2048, 1) if d == 256 else (4096, 1))
        and k.stride() == ((2048, 1) if d == 256 else (1024, 1))
        and c.numel() == s.numel() == n * rot
        and c.is_contiguous()
        and s.is_contiguous()
        and c.dtype == s.dtype == q.dtype == k.dtype == torch.bfloat16
        and kw.numel() == d
        and qw.dtype == kw.dtype == (torch.float32 if d == 256 else torch.bfloat16)
    ):
        raise ValueError("Invalid Q/K layout")
    a = torch.empty(n, qh, d, dtype=q.dtype, device=q.device)
    if cache is None:
        if value is not None or slots is not None:
            raise ValueError("KV writes require a cache")
        b = torch.empty(n, kh, d, dtype=q.dtype, device=q.device)
        target = None
    else:
        if not (
            cache.ndim == 4
            and cache.shape[0] == 2
            and cache.shape[2:] == (kh, d)
            and cache.shape[1] >= n
            and cache.stride()[1:] == (kh * d, d, 1)
            and value is not None
            and value.shape == (n, kh, d)
            and value.stride()[1:] == (d, 1)
            and (n == 1 or value.stride(0) == k.stride(0))
            and value.dtype == cache.dtype == q.dtype
            and value.device == cache.device == q.device
            and (
                slots is None
                or (
                    slots.shape == (n,)
                    and slots.dtype == torch.long
                    and slots.is_contiguous()
                    and slots.device == q.device
                )
            )
        ):
            raise ValueError("Invalid KV layout")
        b, target = cache.unbind()
    r.check(
        r.lib.rotary_cache(
            *map(ptr, (q, k, qw, kw, c, s, a, b)),
            ptr(value) if value is not None else None,
            ptr(target) if target is not None else None,
            ptr(slots) if slots is not None else None,
            n,
            d,
            r.handle,
        )
    )
    return a.transpose(0, 1)[None], b


def swiglu(r, gate, up, *, single_round=False):
    """Compute SiLU(gate) * up with the rounding policy of the target model."""
    import torch

    n, d = gate.shape
    if not (
        gate.shape == up.shape
        and gate.stride() == up.stride()
        and gate.stride(1) == 1
        and gate.dtype == up.dtype == torch.bfloat16
    ):
        raise ValueError("Invalid SwiGLU layout")
    y = torch.empty((n, d), dtype=gate.dtype, device=gate.device)
    kernel = r.lib.qwen_swiglu if single_round else r.lib.swiglu
    r.check(kernel(ptr(gate), ptr(up), ptr(y), n, d, gate.stride(0), r.handle))
    return y


def exchange_norm(r, x, w, skip):
    """Fuse TP8 sum, residual and RMSNorm for a full verification block."""
    import torch

    if x.shape != (8, 5120) or not r.capturing:
        return residual_norm(r, r.exchange(x), w, skip)
    if not (
        x.is_contiguous()
        and skip.is_contiguous()
        and skip.shape == x.shape
        and x.dtype == skip.dtype == torch.bfloat16
        and w.shape == (5120,)
        and w.is_contiguous()
        and w.dtype == torch.float32
        and x.device == skip.device == w.device
    ):
        raise ValueError("Invalid TP8 RMSNorm inputs")
    residual = torch.empty_like(x)
    norm = torch.empty_like(x)
    r.check(
        r.lib.exchange_norm(
            ptr(r.boxes),
            r.device,
            ptr(r.state),
            ptr(x),
            ptr(skip),
            ptr(w),
            ptr(residual),
            ptr(norm),
            r.handle,
        )
    )
    return residual, norm
