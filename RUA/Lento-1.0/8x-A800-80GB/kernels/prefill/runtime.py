"""In-process A800 graph construction, outside the request hot path."""
import ctypes
import gc
import json
import threading
from contextlib import contextmanager
from types import SimpleNamespace as NS

import torch

from . import molmo
from .camera import FixedCamera
from .kv_copy import Move
from .paths import LIB, SOURCE
from .policy import schedule, supported
from .prefill import Pipeline, finalize


def sync():
    for device in range(8):
        torch.cuda.synchronize(device)


class OptimizedRuntime:
    """Live for the full service lifetime, including dynamically captured shapes."""

    def __init__(self, rt):
        if not __debug__:
            raise RuntimeError("A800 kernels require Python shape checks")
        if torch.cuda.device_count() != 8 or any(
            torch.cuda.get_device_capability(i) != (8, 0) for i in range(8)
        ):
            raise RuntimeError(
                "This kernel set targets 8 x SM80."
            )
        missing = sorted(
            p.stem
            for p in (SOURCE / "source").iterdir()
            if p.suffix in (".cpp", ".cu") and not (LIB / (p.stem + ".so")).is_file()
        )
        if missing:
            raise RuntimeError(
                f"Run bash scripts/build.sh before starting integrated. Missing {missing}"
            )
        self.m = rt.model
        self.obs = rt.observer
        self.shared = rt.shared
        self.streams = {}
        self.packed = {}
        self.aligned = {}
        self.graphs = {}
        self.lock = threading.RLock()
        for device in range(8):
            torch.cuda.set_per_process_memory_fraction(0.85, device)
        self.m.prefill_backend = self.obs.prefill_backend = self

    def supports(self, model, key):
        return supported(key, model is self.obs)

    def share_weights(self, r):
        # The observer uses distinct activations but the same immutable weights.
        src = self.m.ranks[r.device]
        for layer, target in zip(r.layers, src.layers, strict=True):
            for key in ("projection", "up", "down", "output"):
                if getattr(layer, key) is not getattr(target, key):
                    raise RuntimeError("Unexpected observer weight layout")
        self.packed[id(r)] = {
            k: {
                id(o): vals[id(b)]
                for o, b in zip(r.layers[:-1], src.layers[:-1], strict=True)
            }
            for k, vals in self.packed[id(src)].items()
        }
        self.aligned[id(r)] = self.aligned[id(src)]

    @torch.inference_mode()
    def capture(self, model, key, arenas):
        observer = model is self.obs
        rows = key[1]
        config = schedule(rows, observer)
        with self.lock:
            pipes = []
            for r, arena in zip(model.ranks, arenas, strict=True):
                if observer and id(r) not in self.packed:
                    self.share_weights(r)
                with r.active():
                    pipe = Pipeline(self, r, config, rows, observer)
                    pipes.append(pipe)

                    def forward(rank=r, data=arena, pipeline=pipe):
                        return model._forward(rank, data, pipeline=pipeline)

                    r.capture(key, forward, 0)
            finalize(pipes)
            self.graphs[key] = pipes
        print("A800 prefill", key, config["red"], "tile", config["tile"], flush=True)

    def prepare_molmo(self):
        config = json.loads((SOURCE / "molmo.json").read_text())
        self.shared.fixed_camera = prepare_grounder(self, config)
        print(
            "A800 ready",
            len(self.graphs),
            "Lento graphs and 6 Molmo graphs",
            flush=True,
        )


@contextmanager
def capture_stream(ctx, r):
    # Capture optimized roots in an isolated pool. Keep the stream alive.
    forbidden = {v.stream.cuda_stream for v in (ctx.m.ranks[6], ctx.obs.ranks[6], r)}
    forbidden.add(r.qkv_stream20.cuda_stream)
    forbidden.update(s.cuda_stream for (d, _, _), s in ctx.streams.items() if d == 6)
    for _ in range(32):
        side = torch.cuda.Stream(device=6, priority=r.stream.priority)
        if side.cuda_stream not in forbidden:
            break
    else:
        raise RuntimeError("No independent Molmo capture stream")
    ctx.streams[6, "molmo", side.priority] = side
    old = r.pool
    with r._capture_stream(side), r.active():
        r.pool = torch.cuda.graph_pool_handle()
        try:
            yield
        finally:
            r.pool = old


@torch.inference_mode()
def prepare_grounder(ctx, c):
    """Install optimized fixed-camera roots while keeping general RGB queries valid."""
    sh = ctx.shared
    g = sh.g
    r = sh.r
    a = sh.a
    assert r.device == 6 and not g.batched
    sync()
    need = {("frame", 0), ("frame", 1), "query", 1, 2, 8}
    assert set(r.graphs) == need | {"grounder", "variable"}, list(r.graphs)
    for k in list(r.graphs):
        r.release(k)
    g.submissions.clear()
    gc.collect()
    with torch.cuda.device(6):
        torch.cuda.empty_cache()
    banned = {
        ctx.m.ranks[6].stream.cuda_stream,
        ctx.obs.ranks[6].stream.cuda_stream,
        r.stream.cuda_stream,
    }
    banned.update(
        x.cuda_stream for (d, slot, priority), x in ctx.streams.items() if d == 6
    )
    for _ in range(32):
        side = torch.cuda.Stream(device=6, priority=r.stream.priority)
        if side.cuda_stream not in banned:
            break
    assert side.cuda_stream not in banned
    r.qkv_stream20 = side
    r.qkv_rank20 = NS(device=6, handle=ctypes.c_void_p(side.cuda_stream))
    ids = FixedCamera(g, c["host"])
    ids.move = (Move(), c["move"])

    def alias(module, v):
        w = module.weight
        assert (
            v.shape == w.shape
            and v.dtype == w.dtype == torch.bfloat16
            and v.device == w.device
        )
        assert torch.equal(w.view(torch.int16), v.view(torch.int16))
        module.weight = torch.nn.Parameter(v, requires_grad=False)

    def packed(g, c):
        result = []
        total = 0
        assert len(g.text.layers) == 36
        for i, l in enumerate(g.text.layers):
            if i and (i % 6 == 0 or torch.cuda.mem_get_info(6)[0] < 14000 * 2**20):
                r.stream.synchronize()
                torch.cuda.empty_cache()
            value, size = molmo.pack(NS(text=NS(layers=[l])), c)
            (w,) = value
            ga, up = w["GU"].T.chunk(2, dim=0)
            k, v = w["kv"].chunk(2, dim=0)
            alias(l.mlp.gate_proj, ga)
            alias(l.mlp.up_proj, up)
            alias(l.mlp.down_proj, w["D"].T)
            alias(l.self_attn.k_proj, k)
            alias(l.self_attn.v_proj, v)
            result.append(w)
            total += size
        r.stream.synchronize()
        torch.cuda.empty_cache()
        return result, total

    with r.active():
        p = molmo.configure(g, c, packed)
        r.stream.synchronize()
    ctx.molmo = p
    with capture_stream(ctx, r):
        assert c["image"]["vec"]["dual"] and all(c["d" + str(w)] for w in (1, 2, 8))
        for i in range(2):

            def frame(i=i):
                feat = p._vision(a)
                p.dual_slot = g.prefix_views[i]
                p._image_prefix(r, a, feat)

            r.capture(("frame", i), frame, None)

        def query():
            if not r.capturing:
                r.state[2] = g.length
            return p._text_suffix(r, a)

        r.capture("query", query, 0)
        for w in (1, 2, 8):
            r.capture(w, lambda w=w: p._decode(r, w), w)
        r.stream.synchronize()
    # Keep the original general roots for queries that do not match the cached frames.
    with r.active():
        # All former roots have been released. The old host allocator pool has zero live graphs.
        r.pool = torch.cuda.graph_pool_handle()
        r.capture("grounder", lambda: g._prefill(r, a), 0)

        def variable():
            if not r.capturing:
                r.state[2] = g.length
            return g._prefill(r, dict(a, last=r.state[2:3]))

        r.capture("variable", variable, 0)
        r.stream.synchronize()
    sync()
    for width in (1, 2, 8):
        if r.graph_table[width].item() != r.graphs[width][0].value:
            raise RuntimeError("Stale Molmo decode graph")
    if min(torch.cuda.mem_get_info(d)[0] for d in range(8)) < 8 * 1024**3:
        raise RuntimeError("Less than 8 GiB left after Molmo graph capture")
    return ids
