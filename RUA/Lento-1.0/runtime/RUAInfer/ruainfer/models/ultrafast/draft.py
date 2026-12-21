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

"""TP8 DFlash2 for one greedy Lento request.

Adapted from the vLLM contributors' Apache-2.0 qwen3_dflash2 and
dflash2/speculator. No vLLM imports, request queues or paged caches.
"""

from __future__ import annotations

from types import SimpleNamespace

from .fused import residual_norm, swiglu
from .graphs import ptr
from .lento import _project, _rms

TAPS = (5, 19, 33, 47, 61)


def _conv(r, x, coeff, base, skip=None):
    import torch

    if not (
        x.shape == (8, 5120)
        and x.is_contiguous()
        and coeff.shape == (8, 2, 320)
        and coeff.stride() == (1280, 320, 1)
        and base.is_contiguous()
        and base.numel() == 10240
        and x.dtype == coeff.dtype == base.dtype == torch.bfloat16
    ):
        raise ValueError("Unexpected DFlash2 convolution layout")
    if skip is not None and (
        not skip.is_contiguous() or skip.shape != x.shape or skip.dtype != x.dtype
    ):
        raise ValueError("Unexpected draft residual")
    out = torch.empty_like(x)
    r.check(
        r.lib.grouped_conv(
            ptr(x),
            ptr(coeff),
            ptr(base),
            None if skip is None else ptr(skip),
            ptr(out),
            r.handle,
        )
    )
    return out


def _store(r, x, kw, rope, pos, cache, qw=None):
    """Rotate and cache five context KV pairs or one layer of eight proposals."""
    import torch

    n = pos.numel()
    proposal = qw is not None
    if not (
        x.shape == (n, 768 if proposal else 1280)
        and cache.shape == ((2, r.context, 128) if proposal else (5, 2, r.context, 128))
        and kw.numel() == (128 if proposal else 640)
        and rope.shape == (2, r.context + 8, 128)
        and pos.shape == (n,)
        and pos.dtype == torch.long
        and pos.is_contiguous()
        and pos.device == x.device
        and all(
            t.is_contiguous() and t.dtype == torch.bfloat16 and t.device == x.device
            for t in (x, kw, rope, cache)
        )
        and (
            not proposal
            or (
                n == 8
                and qw.numel() == 128
                and qw.is_contiguous()
                and qw.dtype == x.dtype
                and qw.device == x.device
            )
        )
    ):
        raise ValueError("Invalid DFlash2 KV projection")
    q = torch.empty(n, 4, 128, device=x.device, dtype=x.dtype) if proposal else None
    r.check(
        r.lib.draft_cache(
            ptr(x),
            ptr(qw) if proposal else None,
            ptr(kw),
            ptr(rope),
            ptr(pos),
            ptr(cache),
            ptr(q) if proposal else None,
            n,
            r.context,
            rope.stride(0),
            r.handle,
        )
    )
    return q


def _block_attention(q, cache, cu_q, cu_k):
    """Allow all eight proposal keys and the previous 2047 positions per row."""
    import torch

    ck, cv = cache.unbind()
    return torch.ops.aten._flash_attention_forward(
        q,
        ck[:, None],
        cv[:, None],
        cu_q,
        cu_k,
        8,
        len(ck),
        0.0,
        False,
        False,
        window_size_left=2047,
        window_size_right=7,
    )[0]


def vocab(r, x, k):
    """Exchange only local maxima with losslessly packed 16-bit shard offsets."""
    import torch
    from torch.nn import functional as F

    scores = F.linear(x, r.head)
    n, shard = scores.shape
    assert shard == 31040
    val, idx = scores.max(-1, keepdim=True) if k == 1 else scores.topk(k, dim=-1)
    packed = torch.stack([val, idx.to(torch.int16).view(torch.bfloat16)])
    all_values, offsets = r.exchange(packed, 2).view(8, 2, n, k).unbind(1)
    values = all_values.transpose(0, 1).reshape(n, -1)
    ids = offsets.view(torch.int16).long() + r.steps[:8, None, None] * shard
    ids = ids.transpose(0, 1).reshape(n, -1)
    if k == 1:
        return ids.gather(1, values.argmax(-1, keepdim=True)).flatten()
    best, indices = values.topk(k, dim=-1)
    return ids.gather(1, indices), best


class Draft:
    """Each rank owns four query heads, one KV head and a TP8 MLP shard."""

    def __init__(self, r, w):
        import torch

        d = r.device

        def get(name, axis=None):
            x = w[name]
            if axis is not None:
                x = x.chunk(8, axis)[d]
            return x.contiguous().to(d)

        self.fc = get("fc.weight", 0)
        self.hidden_norm = get("hidden_norm.weight")
        self.norm = get("norm.weight")
        self.masks = torch.full((7,), 248070, device=d, dtype=torch.int32)
        self.layers = []
        self.cache = torch.zeros((5, 2, r.context, 128), device=d, dtype=torch.bfloat16)
        inv = 1 / (1e7 ** (torch.arange(0, 128, 2, dtype=torch.float, device=d) / 128))
        angles = (r.steps[:, None] * inv).repeat(1, 2)
        self.rope = torch.stack((angles.cos(), angles.sin())).to(torch.bfloat16)
        for i in range(5):

            def layer(name, axis=None):
                return get(f"layers.{i}." + name, axis)

            def conv(name):
                return (
                    layer(name + "_conv.kernel_projection.weight"),
                    layer(name + "_conv.base_kernel"),
                )

            self.layers.append(
                SimpleNamespace(
                    qkv=torch.cat(
                        [layer(f"self_attn.{p}_proj.weight", 0) for p in "qkv"]
                    ),
                    o=layer("self_attn.o_proj.weight", 1),
                    q=layer("self_attn.q_norm.weight"),
                    k=layer("self_attn.k_norm.weight"),
                    before=layer("input_layernorm.weight"),
                    after=layer("post_attention_layernorm.weight"),
                    up=torch.cat(
                        [
                            layer("mlp.gate_proj.weight", 0),
                            layer("mlp.up_proj.weight", 0),
                        ]
                    ),
                    down=layer("mlp.down_proj.weight", 1),
                    att_conv=conv("attention"),
                    mlp_conv=conv("mlp"),
                )
            )
        self.kv = torch.cat([l.qkv[512:] for l in self.layers])
        self.kscale = torch.stack([l.k for l in self.layers])[:, None, :]
        if d == 0:
            self.projection = get("candidate_selector.hidden_projection.weight")
            self.pred = get("candidate_selector.predecessor_codebook")
            self.succ = get("candidate_selector.successor_codebook")

    def update(self, r, features, pos, rows=0):
        """Transform verified target features. Future slots are masked until replaced."""
        import torch

        n = pos.numel()
        local = _project(torch.cat(features, -1), self.fc, rows)
        full = r.exchange(local, 2).view(8, n, 640).transpose(0, 1).reshape(n, 5120)
        kv = _project(_rms(full, self.hidden_norm.float()), self.kv, rows)
        _store(r, kv, self.kscale, self.rope, pos, self.cache)

    def propose(self, r, embed, pos):
        """Fill slots 1..7 after the anchor. Noncausal within this block only."""
        import torch
        from torch.nn import functional as F

        if r.device == 0:
            x = F.embedding(torch.cat((r.state[16:17], self.masks)), embed)
        else:
            x = torch.empty(8, 5120, device=r.device, dtype=torch.bfloat16)
        x = r.exchange(x, 1)
        cu_q = r.steps[:9:8].int()
        cu_k = torch.cat((cu_q[:1], pos[-1:].int() + 1))
        for l, cache in zip(self.layers, self.cache.unbind(), strict=True):
            _, h = residual_norm(r, x, l.before.float())
            a, b = F.linear(h, l.att_conv[0]).reshape(8, 2, 2, 320).unbind(1)
            h = _conv(r, h, a, l.att_conv[1][0])
            # The next target update overwrites all eight temporary slots.
            # Rejected tokens stay beyond the next block's live KV length.
            q = _store(r, F.linear(h, l.qkv), l.k, self.rope, pos, cache, l.q)
            y = _block_attention(q, cache, cu_q, cu_k)
            y = r.exchange(F.linear(y.reshape(8, 512), l.o))
            x = _conv(r, y, b, l.att_conv[1][1], x)
            _, h = residual_norm(r, x, l.after.float())
            a, b = F.linear(h, l.mlp_conv[0]).reshape(8, 2, 2, 320).unbind(1)
            gate, up = F.linear(_conv(r, h, a, l.mlp_conv[1][0]), l.up).chunk(2, -1)
            y = r.exchange(F.linear(swiglu(r, gate, up), l.down))
            x = _conv(r, y, b, l.mlp_conv[1][1], x)
        h = _rms(x[1:], self.norm.float())
        ids, values = vocab(r, h, 16)
        if r.device == 0:
            hidden = F.linear(h, self.projection)
            predecessors = torch.cat((r.state[16:17].long().expand(1, 16), ids[:-1]))
            edges = torch.bmm(
                self.pred[predecessors] * hidden[:, None],
                self.succ[ids].transpose(1, 2),
            )
            scores = (edges.float() + values.float()[:, None]).contiguous()
            r.check(r.lib.walk(ptr(scores), ptr(ids), ptr(r.state), r.handle))
        # Broadcast bits, not numerical BF16 conversions of large token IDs.
        block = r.exchange(r.state[16:24].view(torch.bfloat16), 1)
        r.state[16:24].copy_(block.view(torch.int32))
