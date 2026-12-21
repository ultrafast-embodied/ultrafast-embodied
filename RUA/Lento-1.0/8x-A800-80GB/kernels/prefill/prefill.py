# SPDX-License-Identifier: Apache-2.0
"""BF16 prefill graph capture for eight A800s. All dispatch occurs before replay."""
import ctypes
from itertools import accumulate
import torch
from torch.nn import functional as F
from ruainfer.models.ultrafast import draft, lento
from ruainfer.models.ultrafast.graphs import ptr
from .paths import LIB
from .policy import tile_sizes, reduction_bounds
from .gdn import rolling_delta


def stream(ctx, r, slot, priority=None):
    if priority is None:
        priority = r.stream.priority
    d = r.device
    tag = (d, slot, priority)
    if tag in ctx.streams:
        return ctx.streams[tag]
    forbidden = {ctx.m.ranks[d].stream.cuda_stream, ctx.obs.ranks[d].stream.cuda_stream}
    if d == 6:
        z = ctx.shared.r
        forbidden.add(z.stream.cuda_stream)
    forbidden.update(t.cuda_stream for k, t in ctx.streams.items() if k[0] == d)
    for _ in range(32):
        v = torch.cuda.Stream(device=d, priority=priority)
        if v.cuda_stream not in forbidden:
            break
    else:
        raise RuntimeError("No free isolated capture stream")
    ctx.streams[tag] = v
    return v


class PeerTable:
    def __init__(self, lib, r, rows):
        self.r = r
        self.stream = r.stream
        self.base = lib
        self.calls = []
        self.planner_broadcast = lib.planner_broadcast
        self.planner_gather = lib.planner_gather
        self.entries = torch.empty(
            (len(r.layers) * (rows // 512 + 5), 32), dtype=torch.int64, device=r.device
        )
        self.ready = False

    def planner_reduce(self, *args):
        assert self.r.capturing and not self.ready and len(args) == 21
        off = len(self.calls)
        assert off < len(self.entries)

        def address(x):
            return x.value if x is not None else 0

        self.calls.append(
            (
                tuple(address(args[i]) for i in (4, 5, 12, 13)),
                tuple(args[i] for i in (9, 10, 11, 17, 18, 19)),
            )
        )
        return self.base.planner_reduce(*args[:3], ptr(self.entries[off]), *args[4:])


def finalize(held):
    tables = [pipe.lib for pipe in held]
    assert [t.r.device for t in tables] == list(range(8))
    resolved = []
    for group in zip(*(t.calls for t in tables), strict=True):
        assert len(set(x[1] for x in group)) == 1
        addresses = [a for v in zip(*(x[0] for x in group), strict=True) for a in v]
        assert len(addresses) == 32
        for i in range(4):
            vec = addresses[i * 8 : i * 8 + 8]
            if i >= 2 and group[0][1][3] == 0:
                assert not any(vec)
            else:
                assert len(set(vec)) == 8 and all(a > 0 and a % 16 == 0 for a in vec)
        resolved.append(addresses)
    assert resolved
    host = torch.tensor(resolved, dtype=torch.int64)
    for t in tables:
        assert not t.ready
        with torch.cuda.device(t.r.device), torch.cuda.stream(t.stream):
            t.entries[: len(resolved)].copy_(host)
        t.stream.synchronize()
        t.ready = True


def pack_output(weight):
    """Arrange 64 x 32 panels so four MMA pairs form one 16-byte store."""
    import torch

    if weight.shape != (5120, 768) or weight.dtype != torch.bfloat16:
        raise ValueError("Expected a BF16 TP8 output projection")
    panels = weight.reshape(80, 2, 4, 4, 2, 24, 32)
    return panels.permute(0, 5, 1, 3, 2, 4, 6).contiguous()


def pack_up(weight):
    """Alternate gate and up channels within each MMA output pair."""
    import torch

    if weight.shape != (4352, 5120) or weight.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 TP8 gate and up weights")
    pairs = weight.reshape(2, 136, 4, 4, 5120)
    return pairs.permute(1, 3, 2, 0, 4).contiguous()


def pack_down(weight):
    """Group consecutive output pairs into one 16-byte store per lane."""
    import torch

    if weight.shape != (5120, 2176) or weight.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 TP8 down weights")
    pairs = weight.reshape(160, 4, 4, 2, 2176)
    return pairs.transpose(1, 2).contiguous()


class _Pipe:
    def __init__(self, ctx, r, c):
        self.c = c
        self.side = stream(ctx, r, "lred", priority=c.get("priority", -1))
        self.handle = ctypes.c_void_p(self.side.cuda_stream)
        self.taps = {id(r.layers[i]) for i in (*draft.TAPS, len(r.layers) - 2)}
        self.overlap = torch.zeros(1, device=r.device, dtype=torch.int32)
        self.tile = c.get("tile", 1536)
        self.look = 0
        self.grid = c.get("grid", 48)
        self.head = c.get("head", 96)
        self.tail = c.get("tail", 108)
        self.pair = c.get("pair")
        self.lib = ctypes.CDLL(str(LIB / (c["red"] + ".so")))

        self.flags = c.get("pack", "")
        self.look = c.get("look", 0)
        self.early = None
        if self.flags:
            self.op = ctypes.CDLL(str(LIB / "lprod1.so"))
            self.table = torch.empty(65536, dtype=torch.float32, device=r.device)
            key = id(r)
            weights = ctx.packed.setdefault(key, {})
            for flag, name, fun in [
                ("U", "up", pack_up),
                ("D", "down", pack_down),
                ("O", "output", pack_output),
            ]:
                if flag in self.flags and flag not in weights:
                    weights[flag] = {
                        id(l): fun(getattr(l, name)) for l in r.layers[:-1]
                    }
            self.weights = weights

    def output_prefix(self, r, layer, x):
        if "O" not in self.flags:
            return F.linear(x, layer.output)
        assert x.is_contiguous() and len(x) % 128 == 0
        out = x.new_empty((len(x), 5120))
        r.check(
            self.op.planner_project_out(
                ptr(x), ptr(self.weights["O"][id(layer)]), ptr(out), len(x), r.handle
            )
        )
        return out

    def up_act(self, r, layer, x):
        assert x.is_contiguous() and len(x) % 128 == 0
        out = x.new_empty((len(x), 2176))
        r.check(
            self.op.planner_up_act(
                ptr(x),
                ptr(self.weights["U"][id(layer)]),
                ptr(out),
                ptr(self.table),
                len(x),
                r.handle,
            )
        )
        return out

    def down(self, r, layer, x, out):
        assert x.is_contiguous() and len(x) % 128 == 0
        r.check(
            self.op.planner_down(
                ptr(x), ptr(self.weights["D"][id(layer)]), ptr(out), len(x), r.handle
            )
        )

    def broadcast(self, r, x):
        import torch

        if "U" in self.flags:
            r.check(self.op.planner_table(ptr(self.table), r.handle))
        if not r.capturing:
            return r.exchange(x, 1)
        # The seven receivers forward disjoint stripes. Rank zero already
        # owns the full input and keeps it until the closing rendezvous.
        out = x if r.device == 0 else torch.empty_like(x)
        r.check(
            self.lib.planner_broadcast(
                ptr(r.boxes),
                r.device,
                ptr(r.state),
                ptr(x),
                ptr(out),
                x.numel(),
                r.handle,
            )
        )
        return out

    def block(self, r, layer, a, skip, following):
        """Overlap paired TP sums with the MLP and the next input projection."""
        import torch
        from torch.nn import functional as F

        sizes = tile_sizes(len(a), self.tile)
        starts = list(accumulate(sizes, initial=0))
        proj, down = reduction_bounds(starts, self.tile)
        for p in (proj, down):
            assert all(x < y for x, y in zip(p, p[1:]))
        residual = torch.empty_like(skip)
        y = torch.empty_like(skip)
        inputs = torch.empty_like(skip)
        # Consecutive down products share storage. A TP sum can now read
        # the end of one product and the beginning of the next in one pass.
        partial = torch.empty_like(skip)
        next_weight = following.before if following is not None else None
        ready = []
        peers = ptr(r.boxes), r.device, ptr(r.state), ptr(self.overlap)

        def task(lo, hi, src, dst, prior, weight, blocks):
            return (
                ptr(src),
                ptr(dst[lo:hi]),
                ptr(prior[lo:hi]),
                ptr(residual[lo:hi]),
                ptr(weight) if weight is not None else None,
                hi - lo,
                lo,
                blocks,
            )

        def reduce(first, second=(None, None, None, None, None, 0, 0, 0)):
            r.check(self.lib.planner_reduce(*peers, *first, *second, self.handle))

        def projection(i, blocks):
            lo, hi = proj[i : i + 2]
            src = prefix if i == 0 else rest[lo - proj[1] : hi - proj[1]]
            return task(lo, hi, src, inputs, skip, layer.after, blocks)

        def product(i, blocks):
            lo, hi = down[i : i + 2]
            return task(lo, hi, partial[lo:hi], y, residual, next_weight, blocks)

        # Hide the first reduction under the rest of the output projection.
        prefix = self.output_prefix(r, layer, a[: proj[1]])
        if r.capturing:
            self.side.wait_stream(r.stream)
            reduce(projection(0, self.head))
            ready.append(self.side.record_event())
        if len(sizes) > 1:
            # A single long GEMM can delay the first TP kernel until its
            # last wave. Give that kernel a chance to start earlier, while
            # writing both products directly into consecutive rows.
            suffix = a[proj[1] :]
            split = self.c.get("split", 2560)
            if 0 < split < len(suffix):
                rest = a.new_empty((len(suffix), len(layer.output)))
                w = layer.output.T
                torch.mm(suffix[:split], w, out=rest[:split])
                torch.mm(suffix[split:], w, out=rest[split:])
            else:
                rest = F.linear(suffix, layer.output)

        for i, src in enumerate(inputs.split(sizes)):
            lo, hi = starts[i : i + 2]
            if r.capturing:
                r.stream.wait_event(ready[i])
                if i == 0 and len(sizes) > 1:
                    self.side.wait_stream(r.stream)
                    reduce(projection(1, self.grid))
                    ready.append(self.side.record_event())
            else:
                # Warmup is single-rank and must never wait on another GPU.
                src.zero_()
                residual[lo:hi].zero_()
                y[lo:hi].zero_()

            if "U" in self.flags:
                hidden = self.up_act(r, layer, src)
            else:
                gate, up = F.linear(src, layer.up).chunk(2, -1)
                hidden = lento.swiglu(r, gate, up, single_round=True)
            if "D" in self.flags:
                self.down(r, layer, hidden, partial[lo:hi])
            else:
                torch.mm(hidden, layer.down.T, out=partial[lo:hi])
            if not r.capturing:
                continue

            self.side.wait_stream(r.stream)
            if i + 2 < len(sizes):
                p = proj[i + 3] - proj[i + 2]
                d = down[i + 1] - down[i]
                if self.pair is None:
                    # Seven or eight ranks own rows. At most 56 rows
                    # per block across owners means at most eight
                    # iterations per CTA even with Molmo running.
                    pb, db = (p + 55) // 56, (d + 55) // 56
                else:
                    # An explicit count retains the fixed-grid schedule.
                    db = self.pair + round(self.pair * (d - p) / (d + p))
                    db = max(1, min(2 * self.pair - 1, db))
                    pb = 2 * self.pair - db
                reduce(projection(i + 2, pb), product(i, db))
                ready.append(self.side.record_event())
            else:
                last = i + 1 == len(sizes)
                if last and following is not None:
                    r.stream.wait_stream(self.side)
                reduce(product(i, self.tail if last else self.grid))

        cut = min(self.look, starts[-2])
        if cut:
            w = self.aligned.get(id(following.projection), following.projection)
            projbuf = y.new_empty((len(y), len(w)))
            torch.mm(y[:cut], w.T, out=projbuf[:cut])
        if r.capturing:
            r.stream.wait_stream(self.side)
        if r.capturing and id(layer) in self.taps:
            r.check(
                self.lib.planner_gather(
                    *peers, ptr(residual), ptr(residual), len(a), self.handle
                )
            )
            if layer is r.layers[-2]:
                r.stream.wait_stream(self.side)
        if cut:
            torch.mm(y[cut:], w.T, out=projbuf[cut:])
            self.early = projbuf
        return residual, y


class Pipeline(_Pipe):
    """One rank of a captured prefill graph. Keep packed tensors and peer addresses alive."""

    rolling_delta = staticmethod(rolling_delta)

    def __init__(self, ctx, r, c, rows, observer):
        super().__init__(ctx, r, c)
        self.lib = PeerTable(self.lib, r, rows)
        self.last_output = r.layers[-1].output
        self.stride = None if observer else ctypes.CDLL(str(LIB / "lstride10.so"))
        self.text_fa = None
        if not observer and c["fa"]:
            fa = ctypes.CDLL(str(LIB / ("lfa%d.so" % c["fa"])))
            self.text_fa = lambda *args: fa.text_fa(*args, 2)
        if id(r) not in ctx.aligned:
            ctx.aligned[id(r)] = {
                id(l.projection): F.pad(l.projection, (0, 0, 0, 2112 - 2060))
                for l in r.layers
                if hasattr(l, "history")
            }
        self.aligned = ctx.aligned[id(r)]

        self.modes = c.get("gemm20", {})
        if self.modes:
            self.alt = ctypes.CDLL(str(LIB / "lprod20.so"))

    def up_act(self, r, layer, x):
        idx = self.modes.get("U", {}).get(str(len(x)))
        if idx is None:
            return super().up_act(r, layer, x)
        assert x.is_contiguous() and len(x) % 128 == 0
        y = x.new_empty((len(x), 2176))
        r.check(
            self.alt.mlp20(
                ptr(x),
                ptr(self.weights["U"][id(layer)]),
                ptr(y),
                len(x),
                ptr(self.table),
                5120,
                idx,
                r.handle,
            )
        )
        return y

    def down(self, r, layer, x, out):
        idx = self.modes.get("D", {}).get(str(len(x)))
        if idx is None:
            return super().down(r, layer, x, out)
        assert x.is_contiguous() and len(x) % 128 == 0
        r.check(
            self.alt.mlp20(
                ptr(x),
                ptr(self.weights["D"][id(layer)]),
                ptr(out),
                len(x),
                ptr(self.table),
                2176,
                idx,
                r.handle,
            )
        )

    def project(self, x, w, rows):
        if self.early is not None:
            out, self.early = self.early, None
            return out if self.stride else out[:, : len(w)].contiguous()
        if id(w) in self.aligned:
            assert not rows
            out = F.linear(x, self.aligned[id(w)])
            return out if self.stride else out[:, :2060].contiguous()
        return lento._project(x, w, rows)

    def output(self, x, w):
        # All earlier output projections are executed in block().
        return F.linear(x, w) if w is self.last_output else x
