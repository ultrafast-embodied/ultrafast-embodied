"""Fixed GPU graph buckets for variable-length Lento tool-call history."""

from pathlib import Path
from collections import OrderedDict
from observer_image import OBSERVER_SIDE
import os
import copy
from ruainfer.models.ultrafast.graphs import Engine
import numpy as np
from run import ROOT, Lento, ground_prompt, pixel, torch
from ruainfer.models.ultrafast.lento import _positions
from gap_rope import Layout
from ruainfer.models.ultrafast.grounder import Grounder
from types import SimpleNamespace

lib = Path(os.environ["U"]) / "driver.so"
models = Path(os.getenv("MODEL_ROOT", ROOT / "models"))


class EncoderCache:
    """Batch-one vLLM encoder-output cache, keyed by the exact post-resize RGB."""

    def __init__(self, model):
        self.cache = OrderedDict()
        self.rank = r = model.ranks[0]
        with r.active():
            side = model.image_side
            self.frame = torch.zeros(side, side, 3, dtype=torch.uint8, device=0)
            self.output = torch.empty(model.image_tokens, 5120, dtype=torch.bfloat16, device=0)
            r.capture(
                "frame", lambda: self.output.copy_(model._vision(self.frame)), None
            )

    def prepare_views(self, pics, *, overlap=False):
        # One stream owns every reference. Copies into the request arena
        # precede eviction and the following replay of the vision graph.
        misses = 0
        selected = []
        for pic in pics:
            rgb = np.asarray(pic)
            if rgb.shape != self.frame.shape or rgb.dtype != np.uint8:
                raise ValueError(f"Expected a {self.frame.shape[0]}px RGB view")
            key = rgb.tobytes()
            if key not in self.cache:
                self.frame.copy_(torch.from_numpy(rgb.copy()), non_blocking=overlap)
                self.rank.launch("frame")
                self.cache[key] = self.output.clone()
                misses += 1
                if len(self.cache) > 12:
                    self.cache.popitem(last=False)
            self.cache.move_to_end(key)
            selected.append(self.cache[key])
        return selected, len(pics) - misses

    def gather(self, pics, target, prepared=None):
        selected, hits = self.prepare_views(pics) if prepared is None else prepared
        if target is not None:
            for dst, view in zip(target.split(self.output.shape[0]), selected, strict=True):
                dst.copy_(view)
        return hits


class Dynamic(Lento):
    encoder = None

    def __init__(self, *, context=34816, capacity=1024):
        super().__init__(
            models / "Lento-1.0",
            lib,
            {},
            context=context,
            capacity=capacity,
            draft=models / "Qwen3.8-27B-DFlash2",
            variable=True,
        )

    @torch.inference_mode()
    def observer_engine(self, *, priority=0):
        """Share immutable weights only. Each role owns an entire request arena."""
        obs = copy.copy(self)
        ctx = 8192 + 256
        Engine.__init__(obs, 8, lib, ctx, 96, [0], self.eos, priority=priority)
        obs.processor = copy.deepcopy(self.processor)
        obs.tok = obs.processor.tokenizer
        obs.buckets = (1536, 1792, 2048, 2304, 2560, 3072, 4096, 8192)
        try:
            for r, src in zip(obs.ranks, self.ranks, strict=True):
                with r.active():
                    r.norm, r.head = src.norm, src.head
                    r.rope = src.rope.new_zeros((2, 1, ctx, 64))
                    r.left_pad = torch.zeros_like(src.left_pad)
                    r.layers = [copy.copy(layer) for layer in src.layers]
                    for layer in r.layers:
                        if hasattr(layer, "cache"):
                            layer.cache = layer.cache.new_zeros((2, ctx, 1, 256))
                        else:
                            for name in ("memory", "history"):
                                slots = torch.zeros_like(
                                    getattr(layer, name + "_slots")
                                )
                                setattr(layer, name + "_slots", slots)
                                setattr(layer, name, slots[0])
                            for name in ("hist_bank", "mem_bank"):
                                vars(layer).pop(name, None)
                    r.draft = copy.copy(src.draft)
                    r.draft.cache = src.draft.cache.new_zeros((5, 2, ctx, 128))
                    r.draft.rope = src.draft.rope[:, : ctx + 8].contiguous()
                r.capture(8, lambda: obs._forward(r, None, True), 8)
                r.capture(1, lambda: obs._forward(r, None), 1)
            # The shallow copy shares immutable weights, never Planner position tables.
            with obs.ranks[0].active():
                obs._setup_vision(OBSERVER_SIDE)
            obs.encoder = EncoderCache(obs)
            obs.capture_lock = self.lock
            return obs
        except BaseException:
            obs.close()
            raise

    buckets = (4096, 8192, 12288, 16384, 24576, 32768)

    @torch.inference_mode()
    def chat(
        self, messages, pics, tools=None, *, limit=None, window=32768, warm_rows=None, post_act=False
    ):
        prepared = None
        if (post_act and self.encoder and not warm_rows and len(pics) == 4
                and all(im.size == (self.image_side, self.image_side) for im in pics)):
            with self.encoder.rank.active():
                prepared = self.encoder.prepare_views(pics, overlap=True)
        text = self.processor.apply_chat_template(
            messages,
            tools=tools,
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )
        if any(im.size != (self.image_side, self.image_side) for im in pics):
            raise ValueError(f"Expected {self.image_side}px camera images")
        if self.encoder:
            # The driver already normalizes these fixed-grid images on GPU.
            token = self.tok.convert_ids_to_tokens(self.image_id)
            ids = self.tok(
                text.replace(token, token * self.image_tokens), return_tensors="pt"
            ).input_ids[0]
        else:
            ids = self.processor(text=text, images=pics, return_tensors="pt").input_ids[
                0
            ]
        count = len(pics)
        length = len(ids)
        # The pad is its own zero-input sequence, excluded from real attention.
        # Synthetic rows do not advance the real M-RoPE positions.
        if length >= window:
            raise ValueError(f"Input exceeds available prefill graphs: {length}")
        size = warm_rows or next(n for n in self.buckets if n > length)
        if size <= length or size > window:
            raise ValueError("Invalid prefill layout")
        key = ("turn", size, count)
        pad = size - length
        patch = torch.where(ids == self.image_id)[0] + pad
        if patch.numel() != self.image_tokens * count:
            raise ValueError("Image placeholders disagree with the camera grid")
        ids = torch.nn.functional.pad(ids, (pad, 0))
        layout = Layout(patch, self.grid_side, self.context, pad)
        if key not in self.roots:
            pos = (_positions(patch, self.context, self.grid_side) - pad).clamp_min_(0)
            rope = self.rotary(pos)
        cu = torch.tensor([0, pad, size], dtype=torch.int32)
        if key not in self.roots:

            def make(r):
                a = self._arena(r, ids, patch, rope, 0 if self.encoder else count)
                with r.active():
                    if self.encoder and r.device == 0:
                        a["encoded_views"] = torch.zeros(
                            self.image_tokens * count, 5120, device=0, dtype=torch.bfloat16
                        )
                        a["patch"] = patch.to(0)
                    a["cu"] = cu.to(r.device)
                    r.left_pad.fill_(pad)
                return a

            print("capturing", key, flush=True)
            # Do not start a cold capture during a concurrent preview launch.
            with self.capture_lock if self.encoder else self.lock:
                self.prepare(key, make, self._forward)
        hits = 0
        for r, a in zip(self.ranks, self.roots[key]):
            with r.active():
                a["cu"].copy_(cu, non_blocking=True)
                r.left_pad.fill_(pad)
                r.local_mrope.stage(a["rope"], layout)
                if r.device == 0:
                    a["patch"].copy_(patch, non_blocking=True)
                    a["ids"].copy_(ids, non_blocking=True)
                    if self.encoder:
                        hits = self.encoder.gather(pics, a["encoded_views"], prepared)
                    else:
                        np.stack(
                            [np.asarray(im) for im in pics],
                            out=a["staging"].numpy()[128:].reshape(count, 512, 512, 3),
                        )
        out = self.run(key, size, limit or self.capacity, speculate=True)
        self.stats.update(graph_rows=size, encoder_hits=hits,
                          early_views=len(pics)-hits if prepared is not None else 0)
        return self.tok.decode(out, skip_special_tokens=False), length, len(out)


class Points(Grounder):
    def __init__(self):
        super().__init__(
            models / "Molmo2-8B", lib, ground_prompt(" ".join(["item"] * 125))
        )
        r = self.ranks[0]
        a = self.roots["grounder"][0]
        with r.active():

            def forward():
                if not r.capturing:
                    r.state[2] = self.length
                return self._prefill(r, dict(a, last=r.state[2:3]))

            r.capture("variable", forward, 0)
        self.roots["variable"] = [a]

    @torch.inference_mode()
    def ground_surface(self, rgb, query):
        ids = self._layout(512, 512, ground_prompt(query))[0]
        if len(ids) > self.length:
            raise ValueError("query exceeds prompt arena")
        a = self.roots["grounder"][0]
        a["staging"].numpy()[128:] = rgb.reshape(-1)
        with self.ranks[0].active():
            a["tokens"][: len(ids)].copy_(torch.from_numpy(ids))
            out = self.run("variable", len(ids), 28, True)
        ans = self.tok.decode(out)
        print("point", query, ans, flush=True)
        try:
            xy = pixel(ans)
        except ValueError:
            xy = None
        return SimpleNamespace(
            found=xy is not None, point_xy=xy, image_size=(512, 512), raw_text=ans
        )


class Map:
    def __init__(self, *, replay_all_proposals=False):
        from ruainfer.config.loader import load_config
        from ruainfer.endpoint.role_worker import endpoint_to_model_config
        from ruainfer.models.fast_perception import FastPerceptionAdapter

        cfg = endpoint_to_model_config(
            load_config(
                ROOT / "runtime/RUAInfer/configs/lento/a800_8gpu.yaml"
            ).endpoints["fastseg"]
        )
        cfg.engine_args.update(
            detector_checkpoint=str(models / "FastSAM-x.pt"),
            matcher_checkpoint=str(models / "siglip2"),
            device="cuda:7",
            naivert=True,
            naivert_library=str(Path(os.environ["RUN_OUTPUT"]) / "kernels.so"),
        )
        if replay_all_proposals:
            # The frozen-kernel A/B harness must feed the same unfiltered
            # proposal count to both the historical and the current library.
            cfg.engine_args.update(
                max_mask_area_ratio=1.0,
                mask_nms_iou=1.0,
                include_unknown=True,
                max_regions_per_frame=0,
            )
        self.adapter = FastPerceptionAdapter(cfg)
        with torch.cuda.device(7):
            self.adapter.load()

    def perceive(self, frames):
        with torch.cuda.device(7):
            out = self.adapter.perceive(
                frames[0].observation_id,
                [
                    dict(
                        camera=f.camera,
                        rgb=f.rgb,
                        valid_depth=np.isfinite(f.world_xyz).all(axis=2),
                    )
                    for f in frames
                ],
            )
        return list(zip(frames, out["frames"])), out["stats"]
