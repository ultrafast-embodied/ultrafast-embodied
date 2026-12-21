"""Use candidate blocks only while capturing Planner's width-8 verification graph."""
import ctypes
import importlib.util
import gc
import os
import hashlib
import sys
from contextlib import contextmanager

from models import Dynamic
from ruainfer.models.ultrafast import draft, lento, fused
from run import torch
from torch.nn import functional as F


def module(folder):
    spec = importlib.util.spec_from_file_location("planner_blocks", folder / "blocks.py")
    blocks = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(folder))
    try:
        # Do not serve a stale pyc when two edits share size and mtime.
        exec(compile((folder / "blocks.py").read_bytes(), str(folder / "blocks.py"), "exec"), blocks.__dict__)
    finally:
        sys.path.pop(0)
    return blocks


class Planner(Dynamic):
    def __init__(self, blocks=None, plugin=None):
        self.blocks = blocks
        self.plugin = ctypes.CDLL(str(plugin)) if plugin else None
        self.probes = {}
        self.mode = "production"
        self.tapes = {}
        self.generations = 0
        self.loads = 1
        self._workspaces = []
        super().__init__()

    @contextmanager
    def _kernels(self, rank):
        previous = rank.lib
        try:
            if self.plugin is not None:
                rank.lib = self.plugin
                # DFlash2's selection policy remains in the frozen library.
                rank.lib.walk = previous.walk
            yield
        finally:
            rank.lib = previous

    def _forward(self, r, arena, verify=False):
        if arena is not None or not verify or self.blocks is None:
            return super()._forward(r, arena, verify)
        return self._verify(r)

    def _save(self, rank, name, tensor):
        # Buffers are allocated by the uncaptured warm-up, never by graph replay.
        if self.mode == "production" or (self.mode == "oracle" and name != "hidden"):
            return
        key = (rank.device, name)
        if not rank.capturing:
            self.probes[key] = tensor.new_empty(((self.capacity + 7) // 8, *tensor.shape))
        else:
            self.probes[key].index_copy_(0, self.slot, tensor.unsqueeze(0))

    @lento._stable_gemm()
    def _verify(self, r):
        b = self.blocks
        ids = r.state[16:24]
        pos = r.steps[:8] + r.state[6:7]
        r.draft.propose(r, self.embed, pos)
        forced = self.mode in ("teacher", "oracle")
        if forced:
            # Index 1 is the first token emitted by the unchanged prefill graph.
            # Record the real proposals BEFORE replacing the verifier inputs.
            offset = r.state[5:6].long()
            self.slot = offset // 8
            self._save(r, "draft", ids[1:])
            tape = self.tapes[r.device]
            ids.copy_(tape.index_select(0, offset + r.steps[:8]))
            following = tape.index_select(0, offset + r.steps[1:9]).long()
        mask = (r.steps[:self.context][None] <= pos[:, None]) & (r.steps[:self.context][None] >= r.left_pad)
        rope = r.rope.index_select(2, pos).unbind()
        x = F.embedding(ids, self.embed) if r.device == 0 else torch.empty(
            8, 5120, device=r.device, dtype=torch.bfloat16)
        x = r.exchange(x, 1)
        self._save(r, "embedding", x)
        r.text_fa = self.fa.text_fa
        with self._kernels(r):
            x, u = b.input_norm(r, x, r.layers[0].before)
            self._save(r, "input_norm", u)
            taps = []
            for i, layer in enumerate(r.layers):
                if i == 0 and forced:
                    slot = r.state[26:27].long()
                    self._save(r, "history", layer.history_slots.index_select(0, slot)[0])
                    self._save(r, "carry", layer.memory_slots.index_select(0, slot)[0])
                if i == 3:
                    self._save(r, "attn_in", u)
                    self._save(r, "skip", x)
                a = b.attention(r, layer, u, pos, rope, mask) if i % 4 == 3 else b.delta(r, layer, u)
                if i == 0:
                    self._save(r, "delta", a)
                    self._save(r, "carry_out", layer.memory_slots[8])
                    self._save(r, "history_out", layer.history_slots[8])
                if i == 3:
                    self._save(r, "attention", a)
                x, u = b.reduce_norm(r, a, layer.after, x)
                if i == 3:
                    self._save(r, "tp8_norm", u)
                    self._save(r, "residual", x)
                if self.mode == "oracle":
                    # Independent calibration: defer the two BF16 SwiGLU roundings.
                    gate, up = F.linear(u, layer.up).float().chunk(2, -1)
                    down = F.linear((F.silu(gate) * up).to(u.dtype), layer.down)
                else:
                    down = b.mlp(r, layer, u)
                if i == 3:
                    self._save(r, "mlp", down)
                if i + 1 < len(r.layers):
                    x, u = b.reduce_norm(r, down, r.layers[i+1].before, x)
                else:
                    x = b.final_reduce(r, x, down)
                if i in draft.TAPS:
                    taps.append(x)
        r.draft.update(r, taps, pos)
        self._save(r, "hidden", x)
        with self._kernels(r):
            predicted = b.output_ids(r, x)
        if not forced:
            return predicted
        self._save(r, "predicted", predicted)
        # Only this unscored graph forces the driver to commit the reference.
        return following

    def install(self, folder=None, library=None, mode="production"):
        if mode not in ("production", "teacher", "oracle"):
            raise ValueError(mode)
        if self.poisoned:
            raise RuntimeError("Cannot reuse a failed engine")
        if self.generations == 0 and folder is None and mode == "production":
            self.generations += 1
            self._record_graphs()
            return
        self.submissions.clear()
        for r in self.ranks:
            r.release(8)
        self.probes.clear()
        self.tapes.clear()
        self.slot = None
        self.blocks = self.plugin = None
        gc.collect()
        # Unique trial directories prevent Python helper modules and CUDA .so
        # handles from a previous candidate leaking into the next capture.
        if folder:
            for name, mod in list(sys.modules.items()):
                filename = getattr(mod, "__file__", None)
                if isinstance(filename, str) and any(filename.startswith(p) for p in self._workspaces):
                    sys.modules.pop(name, None)
            self._workspaces = [str(folder) + os.sep]
            self.blocks = module(folder)
            if library is None:
                if mode not in ("oracle", "teacher"):
                    raise ValueError("No plugin for candidate")
                def attention(r, layer, x, pos, rope, mask):
                    return lento._attention(r, layer, x, pos, rope, r.state[6:7] + 8, self.fa.text_fa)
                def mlp(r, layer, x):
                    gate, up = F.linear(x, layer.up).chunk(2, -1)
                    return F.linear(fused.swiglu(r, gate, up, single_round=True), layer.down)
                def final_reduce(r, skip, down):
                    return skip.float() + r.exchange(down).float()
                self.blocks.attention = attention
                self.blocks.mlp = mlp
                self.blocks.final_reduce = final_reduce
        if library:
            self.plugin = ctypes.CDLL(str(library))
        self.mode = mode
        for r in self.ranks:
            if mode != "production":
                with r.active():
                    self.tapes[r.device] = torch.zeros(self.capacity + 16, dtype=torch.int32, device=r.device)
            r.capture(8, lambda: self._forward(r, None, True), 8)
        self.generations += 1
        if mode == "production":
            self._record_graphs()

    def _record_graphs(self):
        if getattr(self, "graph_evidence", None) is not None:
            from graph_evidence import record
            record(self, self.graph_evidence)

    def force(self, ids):
        if self.mode not in ("teacher", "oracle") or not 2 <= len(ids) <= self.capacity:
            raise ValueError("Invalid forced replay")
        for r in self.ranks:
            with r.active():
                self.tapes[r.device].zero_()
                self.tapes[r.device][1:1+len(ids)].copy_(torch.tensor(ids, dtype=torch.int32))

    def residency(self):
        ids = [self.embed.data_ptr()] + [t.data_ptr() for r in self.ranks
              for t in (r.head, r.layers[0].up, r.layers[-1].down, r.draft.fc)]
        return dict(pid=os.getpid(), loads=self.loads, capture_generation=self.generations,
                    weights_id=hashlib.sha256(str(ids).encode()).hexdigest()[:16])
