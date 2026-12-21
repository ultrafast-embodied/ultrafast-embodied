# Copyright 2026 The RUAInfer Authors.
# SPDX-License-Identifier: Apache-2.0
"""Editable Planner blocks. All returns, TP8 boundaries and graph order are fixed."""
import gc
import torch
from ruainfer.models.ultrafast.graphs import ptr
from torch.nn import functional as F
from ruainfer.models.ultrafast import fused, lento
from ruainfer.models.ultrafast.draft import vocab


def input_norm(rank, x, weight):
    y = torch.empty_like(x)
    rank.check(rank.lib.norm8(ptr(x), ptr(weight), ptr(y), rank.handle))
    return x, y


def delta(rank, layer, x):
    proj = torch.empty((8, 768), device=x.device, dtype=torch.float32)
    mixed = x.new_empty((8, 1280))
    # Append 48 uint32 arrival counters to the FP32 decay workspace.
    decay = torch.empty(96, dtype=torch.float32, device=x.device)
    beta = torch.empty((8, 6), dtype=torch.float32, device=x.device)
    y = x.new_empty((8, 6, 128))
    rank.check(rank.lib.delta_proj8(ptr(x), ptr(_tiles_for(rank, layer.projection, natural=True)), ptr(proj),
                                       ptr(layer.kernel), ptr(layer.A), ptr(layer.bias),
                                       ptr(layer.history_slots), ptr(rank.state), ptr(mixed),
                                       ptr(decay), ptr(beta), rank.handle))
    gated = torch.empty_like(y)
    rank.check(rank.lib.finalize_delta8(ptr(mixed), ptr(decay), ptr(beta), ptr(layer.memory_slots),
                                      ptr(y), ptr(rank.state), ptr(layer.norm), ptr(proj), ptr(gated), rank.handle))
    result = torch.empty_like(x)
    rank.check(rank.lib.post8(ptr(gated), ptr(_tiles_for(rank, layer.output, natural=True)), ptr(result), ptr(rank.boxes) if rank.capturing else None, rank.device, ptr(rank.mail), rank.handle))
    return result


def attention(rank, layer, x, pos, rope, mask):
    proj = x.new_empty((8, 2048))
    q = x.new_empty((8, 3, 256))
    rank.check(rank.lib.proj_rope8(ptr(x), ptr(_tiles_for(rank, layer.projection, natural=True)), ptr(proj),
                                   ptr(layer.q), ptr(layer.k), ptr(rope[0]), ptr(rope[1]), ptr(q),
                                   ptr(layer.cache[0]), ptr(layer.cache[1]), ptr(pos), None, rank.handle))
    ctx = layer.cache.size(1)
    scores = torch.empty((24, ctx + ctx // 64), device=x.device, dtype=torch.float32)
    probs = torch.empty_like(scores)
    out = x.new_empty((8, 768))
    rank.check(rank.lib.grouped_attention8(ptr(q), ptr(layer.cache), ptr(layer.cache[1]), ptr(mask),
                      ptr(pos), ctx, ptr(proj), ptr(scores), ptr(probs), ptr(out), rank.handle))
    result = torch.empty_like(x)
    rank.check(rank.lib.post8(ptr(out), ptr(_tiles_for(rank, layer.output, natural=True)), ptr(result), ptr(rank.boxes) if rank.capturing else None, rank.device, ptr(rank.mail), rank.handle))
    return result


def reduce_norm(rank, x, weight, residual):
    if not rank.capturing:
        return fused.exchange_norm(rank, x, weight, residual)
    out = torch.empty_like(x)
    y = torch.empty_like(x)
    rank.check(rank.lib.exchange_local(ptr(rank.boxes), ptr(rank.mail), rank.device,
                                      ptr(rank.state), ptr(x), ptr(residual), ptr(weight),
                                      ptr(out), ptr(y), rank.handle))
    return out, y


def mlp(rank, layer, x):
    prod = x.new_empty((8, 2176))
    rank.check(rank.lib.gate8(ptr(x), ptr(_tiles_for(rank, layer.up, True, natural=True)),
                              ptr(prod), rank.handle))
    result = torch.empty_like(x)
    rank.check(rank.lib.down8(ptr(prod), ptr(_tiles_for(rank, layer.down, natural=True)),
                              ptr(result), ptr(rank.boxes) if rank.capturing else None, rank.device, ptr(rank.mail), rank.handle))
    return result


def final_reduce(rank, residual, down):
    if not rank.capturing:
        return residual.float() + rank.exchange(down).float()
    y = torch.empty_like(residual, dtype=torch.float32)
    rank.check(rank.lib.last8(ptr(rank.boxes), rank.device, ptr(rank.state),
                              ptr(down), ptr(residual), ptr(y), rank.handle))
    return y


def output_ids(rank, x):
    h = lento._rms(x, rank.norm)
    head = _tiles_for(rank, rank.head, natural=False)
    if not rank.capturing:
        return vocab(rank, h, 1)
    partial = torch.empty((8, 1940), dtype=torch.int32, device=x.device)
    result = torch.empty(8, dtype=torch.int64, device=x.device)
    rank.check(rank.lib.head8(ptr(h), ptr(head), ptr(rank.boxes), rank.device, ptr(rank.state),
                               ptr(partial), ptr(result), rank.handle))
    return result

# Original BF16 weights stay owned by the layers. Only an invertible
# per-shard transpose is cached, once in the uncaptured warm-up.
_tiles = {}


def _tiles_for(rank, w, gate=False, natural=False):
    key = (w.device, w.data_ptr(), gate, natural)
    if key not in _tiles:
        if rank.capturing:
            raise RuntimeError("Missing warm-up for packed weights")
        if not _tiles:
            # Packing a full model shard requires several GiB. Reclaim
            # unreachable Python cycles once, before the first uncaptured
            # allocation. Keep all live packs until their graphs are gone.
            gc.collect()
        n, k = w.shape
        if n == 2048 and k == 5120:
            # Uniform split geometry. Only arithmetic zeroes extend K,
            # and the activation stage zero-fills outside the real input.
            w = F.pad(w, (0, 64))
            k = 5184
        if natural:
            # Within 32 BF16 values, transpose the 4x4 grid of channel pairs.
            w = w.view(n, k // 32, 4, 4, 2).transpose(2, 3).contiguous().view(n, k)
        if gate:
            t = w.view(2, n // 16, 8, k // 32, 32).permute(1, 3, 0, 2, 4)
        else:
            if n % 16:
                w = F.pad(w, (0, 0, 0, 16 - n % 16))
            t = w.view(-1, 2, 8, k // 32, 32).permute(0, 3, 1, 2, 4)
        if n == 5120 and k == 2176:
            # Group even and odd output channels across the MMA halves.
            t = w.view(-1, 8, 2, k // 32, 32).permute(0, 3, 2, 1, 4)
        # First key selects the output-channel count, second the input width.
        layout, parts = {(31040, 5120): (0, 1), (2048, 5184): (4, 3), (2060, 5120): (4, 5), (5120, 768): (4, 2), (4352, 5120): (4, 8), (5120, 2176): (4, 6)}.get((n, k), (0, 1))
        if layout in (2, 3):
            t = t.unflatten(1, (parts, k // (32 * parts))).transpose(1, 2).flatten(1, 2)
        if layout in (1, 3):
            t = t.transpose(1, 2)
        if layout == 4:
            t = t.transpose(0, 1)
        if (n, k) == (5120, 768):
            # Read 16 channels as even/odd fragments, or 8 channels
            # from two adjacent K panels. Restore all 16 BF16 bits.
            source = t.reshape(12, 2, 640, 8, 32).transpose(1, 2).contiguous()
            packed = torch.empty((5 * (source.numel() // 8),), dtype=torch.int32, device=w.device)
            rank.check(rank.lib.post_layout8(ptr(source), ptr(packed), rank.handle))
            _tiles[key] = packed
        elif (n, k) == (2060, 5120):
            # Pair adjacent K records within a warp to coalesce both
            # byte planes. Originals and all exceptional words remain intact.
            source = t.reshape(80, 2, 258, 8, 32).transpose(1, 2).contiguous()
            packed = torch.empty((5 * (source.numel() // 8),), dtype=torch.int32, device=w.device)
            rank.check(rank.lib.delta_layout8(ptr(source), ptr(packed), rank.handle))
            _tiles[key] = packed
        elif (n, k) == (5120, 2176):
            # Narrow byte planes are a bijection with the unmodified BF16
            # words. Outlying upper bytes are retained without approximation.
            source = t.contiguous()
            packed = torch.empty((5 * (source.numel() // 8),), dtype=torch.int32, device=w.device)
            rank.check(rank.lib.down_layout8(ptr(source), ptr(packed), rank.handle))
            _tiles[key] = packed
        elif gate and (n, k) == (4352, 5120):
            # No conversion of weight precision. Reproduce the complete
            # original BF16 words by interleaving low bytes and sign/exponent
            # bits, with verbatim upper bytes for every out-of-range vector.
            source = t.contiguous()
            packed = torch.empty((5 * (source.numel() // 8),), dtype=torch.int32, device=w.device)
            rank.check(rank.lib.planew(ptr(source), ptr(packed), rank.handle))
            _tiles[key] = packed
        elif (n, k) == (31040, 5120):
            # This byte-plane is lossless, including raw exceptional upper bytes.
            source = t.contiguous()
            packed = torch.empty((5 * (source.numel() // 8),), dtype=torch.int32, device=w.device)
            rank.check(rank.lib.planehead(ptr(source), ptr(packed), rank.handle))
            _tiles[key] = packed
        else:
            _tiles[key] = t.contiguous()
    return _tiles[key]
