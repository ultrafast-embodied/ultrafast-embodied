"""Autoregressive history reuse for the two-camera control loop."""

import copy
import time

from run import torch
from gap_rope import Layout
from ruainfer.models.ultrafast.lento import _positions


# Checkpoint granularity is independent of the number of captured layouts.
BLOCK = 256
BUCKET = 1024
PREFILL_LAYOUTS = range(BUCKET, 20481, BUCKET)
# Ultrafast preview chunk size, independent of the vLLM scheduler budget.
CHUNK = 4096
WINDOW = 32768


def gdn_boundary(length):
    """Last reusable GDN position for the official TP8 DFlash2 configuration."""
    # The vLLM Mamba scheduler backs off one full cache block for Eagle.
    # This affects the WY tile origin. Our checkpoint stride stays at 256.
    block = 416
    return max(0, length // block - 1) * block


def suffix_rows(length, hit, window=WINDOW):
    # Use a short final bucket at the context boundary. Its end must fit
    # both the recurrent bank and the attention arena.
    return min(window - hit, ((length - hit + BUCKET - 1) // BUCKET) * BUCKET)


def preview_rows(length, hit, first_image, window, chunks):
    """Use the smallest captured chunk that preserves the best suffix layout."""
    valid = [n for n in chunks if hit + n <= first_image]
    return min(
        valid,
        key=lambda n: (suffix_rows(length, hit + n, window), n),
        default=0,
    )


def prefix_length(previous, ids, first_image):
    # A changed image has the same placeholder IDs. Never cache past the
    # first visual token, even if an observation happens to be repeated.
    n = min(len(previous), len(ids), first_image)
    if n == 0:
        return 0
    diff = (previous[:n] != ids[:n]).nonzero()
    return (int(diff[0, 0]) if len(diff) else n) // BLOCK * BLOCK


class Rolling:
    """KV is retained in place. Each recurrent layer saves an aligned carry."""

    @torch.inference_mode()
    def __init__(self, model, *, window=WINDOW, chunks=(CHUNK,)):
        if (
            window % BLOCK
            or window < 512
            or window + model.capacity + 7 > model.context
        ):
            raise ValueError("Invalid rolling prefill window")
        if not chunks or any(n <= 0 or n > CHUNK or n % BLOCK for n in chunks):
            raise ValueError("Invalid preview chunk")
        self.chunks = tuple(chunks)
        self.window = window
        self.m = model
        self.reset()
        if model.peer_vision is None:
            model.peer_vision = (
                copy.deepcopy(model.vision).to(1),
                model.pos.to(1),
                tuple(t.to(1) for t in model.rot),
            )
            torch.cuda.synchronize(1)
        if not hasattr(model.ranks[0].layers[0], "mem_bank"):
            for rank in model.ranks:
                with rank.active():
                    for layer in rank.layers:
                        if hasattr(layer, "history"):

                            def bank(t):
                                return t.new_zeros((1 + self.window // BLOCK, *t.shape))

                            layer.hist_bank = bank(layer.history)
                            layer.mem_bank = bank(layer.memory)

    def reset(self):
        self.previous = torch.empty(0, dtype=torch.long)
        self.preview = None

    def encode(self, messages, tools):
        m = self.m
        text = m.processor.apply_chat_template(
            messages,
            tools=tools,
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )
        # 512x512, 16px ViT patch and 2x2 spatial merger.
        token = m.tok.convert_ids_to_tokens(m.image_id)
        ids = m.tok(text.replace(token, token * 256), return_tensors="pt").input_ids[0]
        patch = torch.where(ids == m.image_id)[0]
        if len(ids) > self.window or patch.numel() != 512:
            raise ValueError(
                f"Expected two 512px views within {self.window} tokens, got {len(ids)} tokens and {patch.numel()} patches"
            )
        return ids, patch

    @torch.inference_mode()
    def warmup(self, sizes):
        """Capture common layouts at startup. No episode KV is marked usable."""
        if len(self.previous):
            raise RuntimeError("Prewarm only between episodes")
        m = self.m
        for n in sizes:
            if n < 512 or n > self.window or n % BLOCK:
                raise ValueError(f"Invalid graph size {n}")
            key = ("rolling", n)
            if key in m.roots:
                continue
            ids = torch.zeros(n, dtype=torch.long)
            patch = torch.arange(n - 512, n)
            pos = _positions(patch, m.context)
            rope = m.rotary(pos)
            print("preparing", key, flush=True)
            m.prepare(key, lambda r: self.make(r, ids, patch, rope, 0, n), m._forward)

    @torch.inference_mode()
    def warm_chunk(self):
        m = self.m
        if len(self.previous):
            raise RuntimeError("Only capture the preview graph between episodes")
        rope = m.rotary(torch.arange(m.context).repeat(3, 1))
        for rows in self.chunks:
            key = ("text", rows)
            if key not in m.roots:
                ids = torch.zeros(rows, dtype=torch.long)
                m.prepare(
                    key,
                    lambda r, seq=ids: self.make(r, seq, None, rope, 0, len(seq)),
                    m._forward,
                )

    def make(self, r, ids, patch, rope, hit, last):
        n = len(ids)
        with r.active():
            slot = torch.tensor([hit // BLOCK], device=r.device)
            ends = torch.arange(BLOCK, n + 1, BLOCK, device=r.device)
            tail = torch.tensor([last], device=r.device)
            # Addresses of the tensors below stay fixed on replay.
            a = dict(
                ids=ids.to(r.device),
                rope=rope.to(r.device),
                slot=slot,
                last=tail,
                gdn_cut=torch.zeros_like(tail),
                block=BLOCK,
                resident=True,
                staging=torch.empty(128, pin_memory=True, dtype=torch.uint8),
                cu=(
                    torch.tensor([0, n], dtype=torch.int32, device=r.device),
                    torch.tensor([0, hit + n], dtype=torch.int32, device=r.device),
                ),
                save=torch.arange(1, 1 + n // BLOCK, device=r.device) + hit // BLOCK,
                gather=(
                    torch.cat((ends, tail))[:, None]
                    + torch.arange(-3, 0, device=r.device)
                ).flatten(),
            )
            if patch is not None:
                a["parallel_views"] = True
            if patch is not None and r.device < 2:
                a["input"] = torch.zeros(
                    1, 512, 512, 3, dtype=torch.uint8, device=r.device
                )
            if patch is not None and r.device == 0:
                a["patch"] = patch.to(0)
            r.left_pad.zero_()
            return a

    def _stage(self, key, seq, hit, last):
        # vLLM Scheduler._mamba_block_aligned_split and MambaManager:
        # only a full aligned block can publish a reusable carry.
        n = len(seq)
        # A text preview is a prefix of a future request. Its own length
        # must never cause a split in the middle of that future prefix.
        cut = gdn_boundary(hit + last) - hit if key[0] == "rolling" else 0
        for r, a in zip(self.m.ranks, self.m.roots[key], strict=True):
            with r.active():
                r.left_pad.zero_()
                a["last"].fill_(last)
                a["gdn_cut"].fill_(cut)
                a["slot"].fill_(hit // BLOCK)
                a["cu"][1][1].fill_(hit + n)
                a["save"].copy_(r.steps[1 + hit // BLOCK:1 + hit // BLOCK + n // BLOCK])
                a["gather"][-3:].copy_(r.steps[last - 3:last])
                if r.device == 0:
                    a["ids"].copy_(seq, non_blocking=True)

    @torch.inference_mode()
    def preview_text(self, messages, tools):
        """Publish tentative text KV only. Never sample an action or advance RPent."""
        self.preview = None
        m = self.m
        begin = time.perf_counter()
        ids, patch = self.encode(messages, tools)
        reusable = min(int(patch[0]), gdn_boundary(len(ids)))
        hit = prefix_length(self.previous, ids, reusable)
        rows = preview_rows(len(ids), hit, reusable, self.window, self.chunks)
        key = ("text", rows)
        if not rows or key not in m.roots:
            return
        end = hit + rows
        self.reset()
        self._stage(key, ids[hit:end], hit, rows)
        launch = time.perf_counter()
        # The device scheduler stops at the first logit. No decode writes KV.
        m.run(key, end, 1)
        self.previous = ids[:end].clone()
        self.preview = (
            messages,
            tools,
            ids,
            patch,
            dict(
                begin=begin,
                launch=launch,
                end=time.perf_counter(),
                base=hit,
                rows=rows,
                **m.stats,
            ),
        )

    @torch.inference_mode()
    def chat(
        self,
        messages,
        views,
        tools,
        *,
        limit=None,
        force_cold=False,
        speculate=True,
    ):
        m = self.m
        tentative, self.preview = self.preview, None
        same = tentative is not None and (messages, tools) == tentative[:2]
        ids, patch = tentative[2:4] if same else self.encode(messages, tools)
        length = len(ids)
        # A split WY tile changes the row-to-checkpoint mapping after
        # the boundary. A later request may move it in either direction.
        reusable = min(int(patch[0]), gdn_boundary(length))
        hit = 0 if force_cold else prefix_length(self.previous, ids, reusable)
        preview = None
        cached = hit
        if tentative:
            preview = tentative[-1]
            # Same-turn work is never reported as cross-turn cache reuse.
            cached = min(hit, preview["base"])
            preview.update(reused=hit - cached, unchanged=same)
        last = length - hit
        n = suffix_rows(length, hit, self.window)
        assert n % BLOCK == 0 and last <= n and last >= 512
        seq = torch.nn.functional.pad(ids[hit:], (0, n - last))
        layout = Layout(patch, 16, m.context)
        key = ("rolling", n)
        cold = key not in m.roots
        # Invalidate before enqueueing any potentially destructive work.
        self.reset()
        if cold:
            rope = m.rotary(_positions(patch, m.context))
            print("capturing", key, flush=True)
            m.prepare(
                key,
                lambda r: self.make(r, seq, patch - hit, rope, hit, last),
                m._forward,
            )
        self._stage(key, seq, hit, last)
        for r, a in zip(m.ranks, m.roots[key], strict=True):
            with r.active():
                r.local_mrope.stage(a["rope"], layout)
                if r.device == 0:
                    a["patch"].copy_(patch - hit, non_blocking=True)
                if r.device < 2:
                    view = views[r.device]
                    if not torch.is_tensor(view):
                        import numpy as np

                        view = torch.from_numpy(np.array(view, copy=True))
                    a["input"][0].copy_(view, non_blocking=True)
        start = time.perf_counter()
        out = m.run(key, length, limit or m.capacity, speculate=speculate)
        self.previous = ids[:reusable].clone()
        stats = dict(
            m.stats,
            cached_input_tokens=cached,
            preview=preview,
            total_language_ms=m.stats["language_ms"]
            + (preview["language_ms"] if preview else 0),
            graph_rows=n,
            new_tokens=last,
            captured=cold,
            launch_time=start,
        )
        return m.tok.decode(out, skip_special_tokens=False), length, len(out), stats
