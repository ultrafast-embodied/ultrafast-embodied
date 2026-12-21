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

"""Bounded device handoff for one two-view approach, with no CPU midpoint."""

from __future__ import annotations

import re
import warnings

import numpy as np

from .graphs import inference, ptr
from .grounder import Grounder

LEFT = 'robo.move_pose(target={"query": "'
RIGHT = '", "camera": "agentview", "offset_xyz": [0, 0, 0.1]}, gripper=-1)'
ROOM = 80


def _map_vocab(source, dest):
    """Translate shared English word pieces and adjust the first word boundary."""
    result = np.full((248320, 2), -1, dtype=np.int32)
    target = dest.get_vocab()
    for piece, i in source.get_vocab().items():
        if i >= len(result):
            continue
        if re.fullmatch(r"Ġ?[A-Za-z]+|,", piece):
            result[i, 0] = target.get(piece, -1)
            if piece.isascii() and piece.isalpha():
                result[i, 1] = target.get("Ġ" + piece, -1)
    return result


def _prefix_context(cuda, device, sms):
    """Select the measured A800 budget or honor an explicit SM request."""
    auto = sms is None
    if auto:
        props = cuda.get_device_properties(device)
        if props.name != "NVIDIA A800-SXM4-80GB" or props.multi_processor_count != 108:
            return None, 0
        sms = 40
    if type(sms) is not int or sms < 0:
        raise ValueError("prefix_sms must be a nonnegative integer or None")
    if sms == 0:
        return None, 0
    try:
        return cuda.GreenContext.create(device_id=device, num_sms=sms), sms
    except (AttributeError, RuntimeError) as exc:
        if not auto:
            raise RuntimeError("Cannot allocate requested prefix SMs") from exc
        warnings.warn(
            f"Using unrestricted prefix because GreenContext failed: {exc}",
            stacklevel=2,
        )
        return None, 0


class Approach:
    """Schedule the current frame and query on separate dependency paths."""

    @inference
    def __init__(self, planner, checkpoint, library, template, *, prefix_sms=None):
        import torch

        self.model = planner
        self.tp = planner.ranks[6]
        if planner.views["planner"] != 2:
            raise ValueError("Expected two views")
        if int(self.tp.graph_table[0]):
            raise ValueError("Planner already connected")
        self.prefix_context, self.prefix_sms = _prefix_context(
            torch.cuda, self.tp.device, prefix_sms
        )
        self.default_schedule = (
            "limited" if self.prefix_context is not None else "overlap"
        )
        self.g = Grounder(checkpoint, library, template(" ".join(["item"] * ROOM)))
        self.rank = r = self.g.ranks[0]
        self.source = planner.roots["planner"][0]["input"][0]
        arena = self.g.roots["grounder"][0]
        self.arena = arena
        t = planner.tok
        left = t.encode(LEFT, add_special_tokens=False)
        right = t.encode(RIGHT, add_special_tokens=False) + [248046]
        self.query_slice = slice(len(left), -len(right))
        marker = self.g.tok.encode(" item", add_special_tokens=False)
        if len(marker) != 1:
            raise ValueError("Expected one marker")
        with r.active():
            self.original = arena["tokens"].clone()
            slots = np.where(self.original.cpu().numpy() == marker[0])[0]
            if len(slots) != ROOM or slots[-1] - slots[0] != ROOM - 1:
                raise ValueError("Grounder prompt missing contiguous query slots")
            if slots[0] < self.g.end or int(arena["patch"].max()) >= self.g.end:
                raise ValueError("Query overlaps image prefix")
            self.rules = torch.tensor(
                [len(left), len(right), int(slots[0]), ROOM, *left, *right],
                dtype=torch.int32,
                device=6,
            )
            self.mapping = torch.from_numpy(_map_vocab(t, self.g.tok)).to(6)
            self.frame = torch.empty(32 + 512**2, dtype=torch.float64, device=6)
            self.host = torch.empty_like(self.frame, device="cpu", pin_memory=True)
            r.graph_table[0] = self.frame.data_ptr()
            self.features = torch.empty(
                len(arena["patch"]), 4096, dtype=torch.bfloat16, device=6
            )
            self.features.zero_()
            self.bound = []
            r.capture("link", self._linked, 0)
        with self.tp.active():
            self.tp.graph_table[0] = r.graphs["link"][0].value
            self.tp.stream.synchronize()
        self.schedule(self.default_schedule)

    @inference
    def schedule(self, mode):
        """Choose a prebound execution order between requests."""
        if mode not in ("original", "batched", "parallel", "overlap", "limited"):
            raise ValueError("Unknown approach schedule")
        with self.model.lock, self.g.lock:
            r = self.rank
            key = None
            if mode in ("overlap", "limited"):
                key = "prefix" if mode == "overlap" else "limited"
                if mode == "limited" and self.prefix_context is None:
                    raise ValueError("Limited schedule requires a prefix context")
                if key not in r.graphs:
                    stream = self.prefix_context.Stream() if mode == "limited" else None
                    r.capture(key, self._stage_frame, None, stream=stream)
                if "joined" not in r.graphs:
                    r.capture("joined", lambda: self._linked(True), 0)
            self.model.side_key = key
            self.model.side = r if key else None
            self.model.parallel_planner = mode == "parallel" or key is not None
            self.model.batched = mode != "original"

    def _prepare_vision(self, key):
        # The two ViTs run on disjoint ranks before the first TP broadcast.
        # The projected image is live until the tail-launched language graph.
        r = self.tp

        def forward():
            r.check(r.lib.fetch_rgb(ptr(self.source), ptr(self.arena["rgb"]), r.handle))
            self.features.copy_(self.g._vision(self.arena))
            return self.model._forward(r, self.model.roots[key][r.device])

        r.capture(("vision", key), forward, 0)
        self.bound.append(key)
        self.model.submissions.clear()

    def _stage_frame(self):
        r = self.rank
        r.check(r.lib.fetch_rgb(ptr(self.source), ptr(self.arena["rgb"]), r.handle))
        self.features.copy_(self.g._vision(self.arena))
        self.g._image_prefix(r, self.arena, self.features)

    def _linked(self, joined=False):
        r = self.rank
        a = self.arena
        r.check(
            r.lib.connect_models(
                ptr(self.tp.state),
                ptr(r.state),
                ptr(a["tokens"]),
                ptr(self.rules),
                ptr(self.mapping),
                self.g.length,
                ptr(self.original),
                r.handle,
            )
        )
        if joined:
            return self.g._text_suffix(r, a)
        return self.g._prefill(r, dict(a, last=r.state[2:3], features=self.features))

    @inference
    def run(self, images, depth, k, transform, *, prefix=None):
        """Return a validated pixel and XYZ after both models finish."""
        with self.model.lock, self.g.lock:
            r = self.rank
            if (
                depth.shape != (512, 512)
                or transform.shape != (4, 4)
                or k.shape != (3, 3)
            ):
                raise ValueError("Invalid camera geometry")
            buf = self.host.numpy()
            buf[:4] = [k[0, 0], k[1, 1], k[0, 2], k[1, 2]]
            buf[4:16] = transform[:3].reshape(-1)
            buf[16:19] = [0, 0, 0.1]
            buf[32:] = depth.reshape(-1)
            r.cpu[:32] = 0
            # Upload camera geometry on the stream that will consume it.
            with (r if self.model.side is not None else self.tp).active():
                self.frame.copy_(self.host, non_blocking=True)
            if prefix is None:
                prefix = ("planner", "suffix") in self.model.roots
            key = self.model._planner_key(prefix)
            if self.model.side is None and key not in self.bound:
                self._prepare_vision(key)
            self.model.generate("planner", images, prefix=prefix, chain=True)
            if r.cpu[8] or not r.cpu[7]:
                raise RuntimeError(f"Invalid GPU handoff (status {r.cpu[8]})")
            count = int(r.cpu[5])
            raw = r.cpu[32 : 32 + count].tolist()
            self.g.last_tokens = raw
            xyz = r.cpu[16:28].view(np.float64)
            self.stats = {
                "tokens": count,
                "input_tokens": int(r.cpu[2]),
                "tail": int(r.cpu[9]),
                "last_ms": int(r.cpu[32 + r.capacity :].view(np.uint64)[count - 1])
                / 1e6,
            }
            return {
                "pixel_xy": r.cpu[28:30].tolist(),
                "world_xyz": xyz[:3].tolist(),
                "target_xyz": xyz[3:].tolist(),
            }

    def close(self):
        """Unregister the device continuation before destroying its graph."""
        with self.model.lock, self.tp.active():
            self.model.submissions.clear()
            self.model.side = None
            self.model.side_key = None
            self.model.parallel_planner = False
            self.model.batched = True
            self.tp.graph_table[0] = 0
            self.tp.stream.synchronize()
            for key in self.bound:
                self.tp.release(("vision", key))
            self.g.close()
            self.prefix_context = None
