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

"""Serialized GPU-resident request arenas and device-launch graphs."""

from __future__ import annotations

import ctypes as C
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

Ptr = C.c_void_p


def inference(fn):
    """Enter inference mode on demand, keeping module import CPU-only."""
    from functools import wraps

    @wraps(fn)
    def wrapped(*args, **kwargs):
        import torch

        with torch.inference_mode():
            return fn(*args, **kwargs)

    return wrapped


def ptr(x):
    """Return an untruncated CUDA pointer."""
    return Ptr(x.data_ptr())


class Rank:
    """Per-GPU stream, arena, graph pool, KV and P2P control state."""

    def __init__(self, device, library, context, capacity, stops, *, priority=0):
        import torch

        self.device = device
        self.lib = C.CDLL(str(Path(library).resolve()))
        self.rt = C.CDLL("libcudart.so." + torch.version.cuda.split(".")[0])
        self.rt.cudaGetErrorString.restype = C.c_char_p
        self.stream = torch.cuda.Stream(device=device, priority=priority)
        self.handle = Ptr(self.stream.cuda_stream)
        self.pool = torch.cuda.graph_pool_handle()
        self.graphs = {}
        self.capacity = capacity
        self.context = context
        self.capturing = False
        self.boxes = None
        with self.active():
            # Independent TP8 stripes for plain and RMSNorm-fused exchanges.
            self.mail = torch.zeros(4 * 1024 * 1024, dtype=torch.uint8, device=device)
            self.state = torch.zeros(
                32 + capacity * 3, dtype=torch.int32, device=device
            )
            self.steps = torch.arange(context + 8, dtype=torch.long, device=device)
            self.graph_table = torch.zeros(9, dtype=torch.long, device=device)
            self.stops = torch.as_tensor(stops, dtype=torch.uint8, device=device)
            self.result = torch.empty(
                32 + capacity * 3, dtype=torch.int32, pin_memory=True
            )
            self.cpu = self.result.numpy()
            self.output = Ptr()
            self.check(
                self.rt.cudaHostGetDevicePointer(
                    C.byref(self.output), ptr(self.result), 0
                )
            )
            self.stream.synchronize()

    @contextmanager
    def active(self):
        """Select this rank's non-default stream."""
        import torch

        with (
            torch.cuda.device(self.device),
            torch.cuda.stream(self.stream),
            torch.inference_mode(),
        ):
            yield

    def check(self, rc):
        """Check runtime and driver errors at the call site."""
        if rc:
            raise RuntimeError(
                f"GPU {self.device}: CUDA {rc} {self.rt.cudaGetErrorString(rc).decode()}"
            )

    def connect(self, ranks):
        """Enable local NVLink peer loads without a host collective."""
        import torch

        with self.active():
            for peer in ranks:
                if peer is self:
                    continue
                if not torch.cuda.can_device_access_peer(self.device, peer.device):
                    raise RuntimeError("TP8 requires all-to-all peer access")
                rc = self.rt.cudaDeviceEnablePeerAccess(peer.device, 0)
                if rc == 704:
                    self.rt.cudaGetLastError()
                else:
                    self.check(rc)
            self.boxes = torch.tensor(
                [r.mail.data_ptr() for r in ranks], device=self.device, dtype=torch.long
            )
            self.stream.synchronize()

    def exchange(self, x, mode=0):
        """Sum, broadcast or gather. Warmup never waits for an unlaunched peer."""
        import torch

        assert x.is_contiguous() and x.dtype == torch.bfloat16
        shape = (*x.shape[:-1], x.shape[-1] * 8) if mode == 2 else x.shape
        if not self.capturing:
            return torch.zeros(shape, device=self.device, dtype=torch.bfloat16)
        y = torch.empty(shape, device=self.device, dtype=torch.bfloat16)
        self.check(
            self.lib.exchange(
                ptr(self.boxes),
                self.device,
                ptr(self.state),
                ptr(x),
                ptr(y),
                y.numel(),
                mode,
                self.handle,
            )
        )
        return y

    def mark(self, slot):
        """Record a prefill phase boundary on the GPU timeline."""
        self.check(self.lib.phase(ptr(self.state), slot, self.handle))

    @contextmanager
    def _capture_stream(self, stream):
        # The torch operators and the native calls must use the same stream.
        if stream is None:
            yield
            return
        original = self.stream, self.handle
        self.stream.synchronize()
        try:
            self.stream, self.handle = stream, Ptr(stream.cuda_stream)
            yield
        finally:
            self.stream, self.handle = original

    def capture(self, key, fn, width, *, stream=None):
        """Warm up math and capture it together with the device scheduler."""
        import torch

        if stream is not None and width is not None:
            raise ValueError("A restricted stream requires a host-only graph")
        with self._capture_stream(stream), self.active():
            self.state.zero_()
            fn()
            self.stream.synchronize()
            graph = torch.cuda.CUDAGraph(keep_graph=True)
            graph.capture_begin(pool=self.pool)
            self.capturing = True
            try:
                if width == 0:
                    self.check(self.lib.init_request(ptr(self.state), self.handle))
                pred = fn()
                if width is not None:
                    assert (
                        pred.is_contiguous()
                        and pred.dtype == torch.long
                        and pred.numel() == max(width, 1)
                    )
                    self.check(
                        self.lib.advance(
                            ptr(self.state),
                            ptr(pred),
                            pred.numel(),
                            self.output,
                            ptr(self.graph_table),
                            ptr(self.stops),
                            self.capacity,
                            self.handle,
                        )
                    )
            finally:
                self.capturing = False
                graph.capture_end()
            # Green context nodes keep their SM assignment on normal stream
            # replay. They cannot be instantiated with DeviceLaunch.
            flags = 4 if stream is None else 0
            executable = Ptr()
            self.check(
                self.rt.cudaGraphInstantiateWithFlags(
                    C.byref(executable),
                    Ptr(graph.raw_cuda_graph()),
                    C.c_ulonglong(flags),
                )
            )
            self.graphs[key] = (executable, graph)
            self.check(self.rt.cudaGraphUpload(executable, self.handle))
            if width:
                self.graph_table[width] = executable.value
            self.stream.synchronize()

    def release(self, key):
        """Release executable before freeing any tensor used by its nodes."""
        with self.active():
            self.stream.synchronize()
            executable, _ = self.graphs.pop(key)
            self.check(self.rt.cudaGraphExecDestroy(executable))

    def launch(self, key):
        """Submit a pre-uploaded root for the local GPU."""
        import torch

        with torch.cuda.device(self.device):
            self.check(self.rt.cudaGraphLaunch(self.graphs[key][0], self.handle))


class _Lane(C.Structure):
    """Static pointers for one CUDA stream, matching submit.cuh."""

    _fields_ = [
        (k, Ptr) for k in ("stream", "graph", "done", "state", "images", "staging")
    ] + [("bytes", C.c_size_t)]


class _Submission:
    """Bind one set of root graphs to persistent input and completion buffers."""

    def __init__(self, engine, key, chain):
        import torch

        def event(r):
            e = torch.cuda.Event()
            e.record(r.stream)
            self.events.append(e)
            return e.cuda_event

        self.events = []
        self.lanes = (_Lane * 8)()
        self.uploaded = Ptr(event(engine.ranks[0]))
        self.consumer = -1
        self.side = None
        self.continuation = None
        self.h2d = 8 * 128
        for r, arena in zip(engine.ranks, engine.roots[key], strict=True):
            graph = key
            if chain and engine.side is None and ("vision", key) in r.graphs:
                self.consumer = r.device
                graph = ("vision", key)
            image = None if arena.get("resident") else arena.get("input")
            size = image.nbytes if image is not None else 0
            stream = r.handle
            if chain and engine.side is not None and r.device == engine.side.device:
                # Favor TP work when it is ready. This stream is joined before
                # submit returns, so it never races another use of the TP pool.
                self.priority = torch.cuda.Stream(device=r.device, priority=-1)
                stream = Ptr(self.priority.cuda_stream)
            self.lanes[r.device] = _Lane(
                stream,
                r.graphs[graph][0],
                event(r),
                ptr(r.state),
                ptr(image) if size else None,
                arena["staging"].data_ptr() + 128,
                size,
            )
            self.h2d += size
        if chain and engine.side is not None:
            r = engine.side
            self.consumer = r.device
            self.side = C.pointer(
                _Lane(
                    r.handle,
                    r.graphs[engine.side_key][0],
                    event(r),
                    None,
                    None,
                    None,
                    0,
                )
            )
            self.continuation = r.graphs["joined"][0]

    def submit(self, engine):
        main = engine.ranks[0]
        for r in engine.ranks:
            r.cpu[:32] = 0
        if self.side is not None:
            # The event DAG already queued the continuation. Suppress the
            # legacy tail launch to avoid executing Grounder twice.
            engine.control[31] = 0
        rc = main.lib.submit_tp8(
            self.lanes,
            ptr(engine.header),
            self.uploaded,
            self.consumer,
            self.side,
            self.continuation,
        )
        if rc:
            engine.poisoned = True
            main.check(rc)


class Engine:
    """One in-flight request, no decode scheduling or per-token D2H on the host."""

    def __init__(
        self,
        world,
        library,
        context,
        capacity,
        stops,
        eos,
        first_device=0,
        *,
        priority=0,
    ):
        import torch

        self.lock = threading.RLock()
        self.ranks = [
            Rank(i + first_device, library, context, capacity, stops, priority=priority)
            for i in range(world)
        ]
        if world > 1:
            for r in self.ranks:
                r.connect(self.ranks)
        self.capacity = capacity
        self.context = context
        self.eos = eos
        self.roots = {}
        self.header = torch.zeros(32, pin_memory=True, dtype=torch.int32)
        self.control = self.header.numpy()
        self.stats = {}
        self.poisoned = False
        self.batched = world == 8 and first_device == 0
        self.submissions = {}
        self.side = None
        self.side_key = None

    def prepare(self, key, make, fn):
        """Cache prefill graphs by geometry and sequence layout, never pixel contents."""
        self.submissions.clear()
        arenas = [make(r) for r in self.ranks]
        backend = getattr(self, "prefill_backend", None)
        if backend is not None and fn == self._forward and backend.supports(self, key):
            backend.capture(self, key, arenas)
        else:
            for rank, arena in zip(self.ranks, arenas, strict=True):
                rank.capture(key, lambda: fn(rank, arena), 0)
        self.roots[key] = arenas
        return arenas

    def run(
        self,
        key,
        length,
        limit,
        point=False,
        host=False,
        *,
        speculate=False,
        chain=False,
    ):
        """Publish every rank before waiting on any completion."""
        if self.poisoned:
            raise RuntimeError("Reload after a CUDA failure")
        if not 0 < limit <= self.capacity or length + limit > self.context:
            raise ValueError("Generation exceeds configured arena")
        self.control[:5] = [limit, point, length, *self.eos]
        if speculate and (
            point or 8 not in self.ranks[0].graphs or length + limit + 7 > self.context
        ):
            raise ValueError(
                "Verification requires an eight-token graph and spare KV slots"
            )
        self.control[29] = host
        if chain and host:
            raise ValueError("GPU chaining cannot use host control")
        self.control[30] = speculate
        self.control[31] = chain
        main = self.ranks[0]
        started = time.perf_counter()
        batched = self.batched and not host
        if batched:
            layout = (key, chain, self.side_key if chain else None)
            plan = self.submissions.get(layout)
            if plan is None:
                plan = self.submissions[layout] = _Submission(self, key, chain)
            plan.submit(self)
            h2d = plan.h2d
            launches = 1
            self._check_status()
            if not main.cpu[7]:
                raise RuntimeError("Missing GPU completion")
        else:
            h2d = 0
            for r, arena in zip(self.ranks, self.roots[key], strict=True):
                r.cpu[:32] = 0
                with r.active():
                    arena["staging"][:128].numpy()[:] = self.control.view(np.uint8)
                    r.check(
                        r.rt.cudaMemcpyAsync(
                            ptr(r.state),
                            ptr(arena["staging"]),
                            C.c_size_t(128),
                            1,
                            r.handle,
                        )
                    )
                    h2d += 128
                    if "input" in arena and not arena.get("resident"):
                        r.check(
                            r.rt.cudaMemcpyAsync(
                                ptr(arena["input"]),
                                Ptr(arena["staging"].data_ptr() + 128),
                                C.c_size_t(arena["input"].nbytes),
                                1,
                                r.handle,
                            )
                        )
                        h2d += arena["input"].nbytes
            if chain:
                for r in self.ranks:
                    if ("vision", key) in r.graphs:
                        r.stream.wait_stream(main.stream)
            launches = 0
            while True:
                for r in self.ranks:
                    if chain and ("vision", key) in r.graphs:
                        # Only wait for the input upload on rank zero. Its graph
                        # has not started at the point where the event was recorded.
                        r.launch(("vision", key))
                    else:
                        r.launch(key)
                launches += 1
                for r in self.ranks:
                    r.stream.synchronize()
                self._check_status()
                if main.cpu[7]:
                    break
                if not host or launches > limit:
                    raise RuntimeError("Missing GPU completion")
                key = int(main.cpu[10])
        count = int(main.cpu[5])
        if not 0 < count <= limit or any(
            not np.array_equal(main.cpu[5:9], r.cpu[5:9])
            or not np.array_equal(main.cpu[32 : 32 + count], r.cpu[32 : 32 + count])
            for r in self.ranks[1:]
        ):
            raise RuntimeError("TP output mismatch")
        tokens = main.cpu[32 : 32 + count].tolist()
        stamps = main.cpu[32 + self.capacity :].view(np.uint64)[:count]
        self.stamps_ms = (stamps / 1.0e6).tolist()
        self.stats = {
            "wall_ms": (time.perf_counter() - started) * 1000,
            "vision_ms": int(main.cpu[24]) / 1000,
            "language_ms": (int(main.cpu[25]) - int(main.cpu[24])) / 1000,
            "devices": len(self.ranks),
            "host_per_rank": launches,
            "waits_per_rank": 0 if batched else launches,
            "host_waits": 1 if batched else launches * len(self.ranks),
            "host_submits": 1 if batched else launches * len(self.ranks),
            "tail_per_rank": int(main.cpu[9]),
            "tokens": count,
            "accepted": int(main.cpu[11]),
            "proposed": int(main.cpu[12]),
            "h2d_bytes": h2d,
            # Compare streams only on the same GPU (TP8 Planner/Observer rank 0).
            "clock_device": main.device,
            "device_begin_ns": int(main.cpu[14:16].view(np.uint64)[0]),
            "device_duration_ns": int(stamps[-1]),
            "first_ms": int(stamps[0]) / 1e6,
            "last_ms": int(stamps[-1]) / 1e6,
        }
        return tokens

    def _check_status(self):
        if any(r.cpu[8] for r in self.ranks):
            self.poisoned = True
            raise RuntimeError(
                f"Device failed: {[r.cpu[:13].tolist() for r in self.ranks]}"
            )

    def close(self):
        """Destroy graphs before releasing their backing memory."""
        with self.lock:
            for r in self.ranks:
                for key in list(r.graphs):
                    r.release(key)
            self.submissions.clear()
            self.roots.clear()
            self.ranks.clear()
