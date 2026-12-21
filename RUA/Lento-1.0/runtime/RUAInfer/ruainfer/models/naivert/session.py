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

"""Single-launch FastSAM-x and SigLIP2 pipeline for Lento camera frames."""

from __future__ import annotations

import ctypes as C
import time
from pathlib import Path
from typing import Any

import numpy as np

# Mirrors Args in kernels.cu. Inputs and device graph handles never move.
PTR = C.c_void_p
_FIELDS = "input im coeff boxes state masks rows rowstats pixels host packed scores ranked next table"


class _Args(C.Structure):
    _fields_ = [(k, PTR) for k in _FIELDS.split()] + [
        ("minpixels", C.c_int),
        ("labels", C.c_int),
        ("conf", C.c_float),
        ("positive", C.c_int),
        ("margin_policy", C.c_int),
        ("margin", C.c_double),
        ("maxpixels", C.c_int),
        ("drop_unknown", C.c_int),
        ("cap", C.c_int),
        ("bf16", C.c_int),
        ("mask_iou", C.c_float),
        ("mask_bits", PTR),
    ]


def _resize_table(torch: Any, device: Any) -> Any:
    # The triangular antialias filter spans fewer than 8 source pixels.
    # Resizing eight periodic impulses recovers the exact installed ATen
    # weights for every possible crop width/height, including image edges.
    x = torch.eye(8, device=device).repeat(1, 64)[None, :, None, :]
    data = (
        torch.stack(
            [
                torch.nn.functional.interpolate(
                    x[..., :w], size=(1, 224), mode="bilinear", antialias=True
                )
                for w in range(1, 513)
            ]
        )
        .reshape(512, 8, 224)
        .transpose(1, 2)
    )
    scale = torch.arange(1, 513, device=device).double().view(-1, 1) / 224
    lo = (
        (
            (torch.arange(224, device=device) + 0.5) * scale - scale.clamp_min(1) + 0.5
        ).int()
        - 1
    ).clamp_min(0)
    weights = torch.gather(
        data, 2, (lo[:, :, None].long() + torch.arange(8, device=device)) % 8
    )
    return torch.cat((lo.float().unsqueeze(-1), weights), 2).contiguous()


class DeviceSession:
    """Own a stream, full request arena and pre-uploaded device graphs.

    The enclosing adapter serializes access until all CPU results are detached.
    """

    def __init__(self, frontend: Any, library: str) -> None:
        import torch

        self.f = frontend
        self.torch = torch
        self.device = torch.device(frontend.device)
        self.lib = C.CDLL(str(Path(library).resolve()))
        if self.lib.abi_size() != C.sizeof(_Args):
            raise RuntimeError("Rebuild the NaiveRT kernels for this version")
        self.rt = C.CDLL("libcudart.so." + torch.version.cuda.split(".")[0])
        self.rt.cudaGetErrorString.restype = C.c_char_p
        self.execs = []
        self.graphs = []
        self.roots = {}
        self.chunks = {}
        self.owned = {}
        self.stream = torch.cuda.Stream(device=self.device)
        self.ptr = PTR(self.stream.cuda_stream)
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with (
            torch.cuda.device(self.device),
            torch.inference_mode(),
            torch.cuda.stream(self.stream),
        ):
            try:
                self._init()
            except Exception:
                self.close()
                raise

    def _check(self, code: int) -> None:
        if code:
            raise RuntimeError(
                f"CUDA failure {code}: {self.rt.cudaGetErrorString(code).decode()}"
            )

    def _init(self) -> None:
        t = self.torch
        f = self.f
        proc = f.processor.image_processor
        if (
            not f.labels
            or f.label_policy not in ("negative_only", "margin")
            or f.reject_margin < 0
            or f.image_size != 640
            or f.max_proposals != 100
            or f.min_mask_pixels < 1
            or (proc.size["height"], proc.size["width"]) != (224, 224)
            or int(proc.resample) != 2
            or tuple(proc.image_mean) != (0.5,) * 3
            or tuple(proc.image_std) != (0.5,) * 3
            or not (proc.do_resize and proc.do_rescale and proc.do_normalize)
            or proc.rescale_factor != 1 / 255
        ):
            raise ValueError(
                "Expected Lento 640 FastSAM and 224 SigLIP2 bilinear settings"
            )
        # Reuse the upstream fused model and its text embeddings. The fixed
        # camera path captures the full pipeline instead of calling replay
        # from inside another capture.
        if f.detector_dtype != "fp16" or f._fastsam_nn is None:
            raise ValueError("Ultrafast needs the A800 FP16 FastSAM CUDA graph preset")
        if len(f.labels) > 239:
            raise ValueError("Vocabulary exceeds the fixed device query")
        self.network = f._fastsam_nn
        self.grid = []
        self.labels = f.text_features.shape[0]
        self.staging = t.empty((256 + 8 * 512 * 512,), dtype=t.uint8, pin_memory=True)
        self.h_input = self.staging.numpy()
        specs = {
            "input": ((256 + 8 * 512 * 512,), t.uint8),
            "im": ((2, 3, 640, 640), t.half),
            "coeff": ((2, 100, 32), t.float32),
            "boxes": ((200, 5), t.float32),
            "ranked": ((200, 6), t.float64),
            "state": ((214,), t.int32),
            "masks": ((200, 512, 512), t.uint8),
            "rows": ((200, 12), t.int32),
            "rowstats": ((200, 512, 32), t.int32),
            "pixels": ((200, 3, 224, 224), f._dtype),
            "mask_bits": ((200, 512 + 100), t.int32),
            "next": ((201,), t.int64),
        }
        self.owned = {
            k: t.empty(shape, dtype=dtype, device=self.device)
            for k, (shape, dtype) in specs.items()
        }
        self.owned["table"] = _resize_table(t, self.device)
        self.in_views = {}
        for frames in (1, 2):
            for channels in (3, 4):
                size = 256 + frames * channels * 512 * 512
                self.in_views[size] = (self.owned["input"][:size], self.staging[:size])
        self.h_input.fill(0)
        self.vocab = [*f.labels, "unknown"]
        self.host = {}
        pointers = {k: v.data_ptr() for k, v in self.owned.items()}
        for name, shape, dtype in (
            ("host", (8 + 200 * 8 + 4,), t.int32),
            ("packed", (200, 32768), t.uint8),
            ("scores", (200, 6), t.float64),
        ):
            pinned = t.empty(shape, dtype=dtype, pin_memory=True)
            self.host[name] = pinned.numpy()
            addr = PTR()
            self._check(
                self.rt.cudaHostGetDevicePointer(
                    C.byref(addr), PTR(pinned.data_ptr()), 0
                )
            )
            pointers[name] = addr.value
        self.args = _Args(
            **pointers,
            minpixels=f.min_mask_pixels,
            labels=self.labels,
            conf=f.proposal_confidence,
            positive=len(f.labels),
            margin_policy=int(f.label_policy == "margin"),
            margin=f.reject_margin,
            maxpixels=int(f.max_mask_area_ratio * 512 * 512),
            drop_unknown=int(not f.include_unknown),
            cap=min(f.max_regions_per_frame, 100),
            bf16=int(f._dtype == t.bfloat16),
            mask_iou=f.mask_nms_iou,
        )
        self.argptr = C.byref(self.args)
        self.owned["pixels"].zero_()
        self.owned["state"].zero_()
        self.owned["input"].zero_()
        # Capture the exact proposal count for score reduction and commit.
        # Capture never executes the tail, so warm up only the math operations.
        self.pool = t.cuda.graph_pool_handle()
        for chunk in range(200, 0, -1):
            self._score(chunk)
            self.chunks[chunk] = self._capture(lambda: self._body(chunk))
        # A full tile of crops may tail-launch itself before the final matcher.
        tile = self._capture(lambda: self._check(self.lib.tile(self.argptr, self.ptr)))
        handles = [tile.value] + [self.chunks[i].value for i in range(1, 201)]
        self.owned["next"].copy_(t.tensor(handles, dtype=t.long))
        for n in (1, 2):
            for _ in range(2):
                self._detect(n)
            self.roots[n] = self._capture(lambda: self._root(n))
            # The detector replaces its anchor grids when the batch changes.
            network = self.network
            grids = [
                (m.anchors, m.strides)
                for m in network.modules()
                if hasattr(m, "anchors") and hasattr(m, "strides")
            ]
            if not grids:
                raise RuntimeError("Cannot retain FastSAM anchor tensors")
            self.grid.extend(grids)
        self.stream.synchronize()
        # Return temporary warm-up allocations before serving shared-GPU requests.
        t.cuda.empty_cache()

    def _capture(self, fn: Any) -> PTR:
        g = self.torch.cuda.CUDAGraph(keep_graph=True)
        g.capture_begin(pool=self.pool)
        try:
            fn()
        finally:
            g.capture_end()
        self.graphs.append(g)
        handle = PTR()
        self._check(
            self.rt.cudaGraphInstantiateWithFlags(
                C.byref(handle), PTR(g.raw_cuda_graph()), C.c_ulonglong(4)
            )
        )
        self.execs.append(handle)
        self._check(self.rt.cudaGraphUpload(handle, self.ptr))
        return handle

    def detector_outputs(self, n: int) -> tuple:
        from ruainfer.models.fast_perception import _unpack_yolo_outputs

        return _unpack_yolo_outputs(self.network(self.owned["im"][:n]))

    def _detect(self, n: int) -> Any:
        t = self.torch
        a = self.owned
        self._check(self.lib.start(self.argptr, n, self.ptr))
        from ruainfer.models.fast_perception.torch_backend import _letterbox_gpu

        image = a["input"][256 : 256 + n * 3 * 512 * 512].view(n, 512, 512, 3)
        chw = image.permute(0, 3, 1, 2).contiguous().half().mul_(1.0 / 255.0)
        a["im"][:n].copy_(_letterbox_gpu(chw, 640))
        det, proto = self.detector_outputs(n)
        if (
            det.shape != (n, 37, 8400)
            or det.dtype != t.half
            or proto.shape != (n, 32, 160, 160)
        ):
            raise ValueError("Unexpected detector output shape or dtype")
        det = det.contiguous()
        order = t.argsort(det[:, 4], dim=1, descending=True, stable=True)
        self._check(
            self.lib.nms(
                self.argptr, n, self.ptr, PTR(det.data_ptr()), PTR(order.data_ptr())
            )
        )
        return t.bmm(a["coeff"][:n], proto.float().reshape(n, 32, -1))

    def _root(self, n: int) -> None:
        logits = self._detect(n)
        self._check(self.lib.regions(self.argptr, n, self.ptr, PTR(logits.data_ptr())))

    def _image_features(self, n: int) -> Any:
        """Match the pinned frontend's SigLIP2 graph shapes and zero padding."""
        t = self.torch
        pixels = self.owned["pixels"][:n]
        encode = self.f._run_siglip_vision_eager
        buckets = sorted(self.f._siglip_graphs)
        if not buckets:
            return encode(pixels).float()
        limit = buckets[-1]
        bucket = next((b for b in buckets if b >= n), limit)
        parts = []
        for block in pixels.split(limit):
            count = len(block)
            if count < bucket:
                block = t.nn.functional.pad(block, (0, 0, 0, 0, 0, 0, 0, bucket - count))
            parts.append(encode(block)[:count].float())
        return parts[0] if len(parts) == 1 else t.cat(parts)

    def _score(self, n: int) -> Any:
        feat = self._image_features(n)
        norm = self.torch.nn.functional.normalize(feat, dim=-1)
        return (norm @ self.f.text_features.T).contiguous()

    def _body(self, n: int) -> None:
        self._check(self.lib.crops(self.argptr, (n - 1) % 64 + 1, self.ptr))
        scores = self._score(n)
        self._check(self.lib.finish(self.argptr, n, self.ptr, PTR(scores.data_ptr())))

    @staticmethod
    def supports(items: list) -> bool:
        """Check the fixed camera geometry before choosing the execution path."""
        return len(items) in (1, 2) and all(x.shape == (512, 512, 3) for x, _ in items)

    def run(self, observation_id: str, items: list) -> tuple[list, dict]:
        """Return the accepted regions after a single request submission."""
        started = time.perf_counter()
        total, launches, counts = self._submit(items)
        frames = self._unpack(len(items), total)
        return frames, {
            "observation_id": observation_id,
            "num_frames": len(items),
            "device_launches": launches,
            "committed": total,
            "detected": counts,
            "frontend_seconds": time.perf_counter() - started,
            "runtime": "naivert",
        }

    def segment(
        self, rgb: np.ndarray, position: int, prompt: str, threshold: float
    ) -> dict | None:
        """Read only the chosen region when a point or text query is supplied."""
        total, _, _ = self._submit([(rgb, None)], position, prompt, threshold)
        k = int(self.host["host"][7])
        if k == -1:
            return None
        if not 0 <= k < total:
            raise RuntimeError("Invalid device selection")
        p = self.host["host"][8 + 8 * k : 16 + 8 * k]
        mask = (
            np.unpackbits(self.host["packed"][k], bitorder="little")
            .view(bool)
            .reshape(512, 512)
        )
        return {
            "score": float(p.view(np.float32)[1]),
            "box_xyxy": p[2:6].astype(float).tolist(),
            "valid_mask": mask,
        }

    def _submit(
        self,
        items: list,
        position: int = -1,
        prompt: str = "",
        threshold: float = 0.0,
        *,
        map_update: Any = None,
    ) -> tuple:
        t = self.torch
        n = len(items)
        if not self.supports(items) or not -2 <= position < 512 * 512:
            raise ValueError("Device session accepts one or two 512x512 RGB frames")
        if map_update is not None:
            # Consume rowstats and ranks in place, without packing masks to host.
            if n != 2 or position != -1:
                raise ValueError("Device map requires both LIBERO views")
            position = -3
        depth = any(valid is not None for _, valid in items)
        buf = self.h_input
        buf[:8].view(np.float64)[0] = threshold
        buf[8:16].view(np.int32)[:] = (position, depth)
        if position == -2:
            buf[16 : 16 + len(self.vocab)] = [
                prompt in name.lower() for name in self.vocab
            ]
        pixels = 512 * 512
        end = 256 + 3 * n * pixels
        for i, (rgb, valid) in enumerate(items):
            start = 256 + i * 3 * pixels
            buf[start : start + 3 * pixels].reshape(512, 512, 3)[:] = rgb
            if depth:
                buf[end + i * pixels : end + (i + 1) * pixels].reshape(512, 512)[:] = (
                    True if valid is None else valid
                )
        self.host["host"][:8] = -1
        with t.cuda.device(self.device), t.inference_mode(), t.cuda.stream(self.stream):
            dst, src = self.in_views[end + n * pixels * depth]
            dst.copy_(src, non_blocking=True)
            self._check(self.rt.cudaGraphLaunch(self.roots[n], self.ptr))
            if map_update is not None:
                map_update()
            self.stream.synchronize()
        total, proposals, launches, error, done, n0, n1 = map(
            int, self.host["host"][:7]
        )
        if (
            error
            or done != 1
            or not 0 <= total <= proposals <= n * 100
            or launches != (proposals + 63) // 64
        ):
            raise RuntimeError(f"Bad device completion: {self.host['host'][:7]}")
        return total, launches, [n0, n1][:n]

    def _unpack(self, n: int, total: int) -> list:
        frames = [[] for _ in range(n)]
        masks = (
            np.unpackbits(self.host["packed"][:total], axis=1, bitorder="little")
            .view(bool)
            .reshape(total, 512, 512)
        )
        for k, m in enumerate(self.host["scores"][:total]):
            ids = m.view(np.int32)
            floats = m.view(np.float32)
            best = self.vocab[ids[2]]
            match = {
                "closed_set_label": best,
                "category": "unknown" if ids[9] else best,
                "cosine_margin": float(m[0]),
                "negative_max_cosine": float(floats[8]),
                "top3": [
                    {"label": self.vocab[ids[2 + j]], "cosine": float(floats[5 + j])}
                    for j in range(min(3, len(self.f.labels)))
                ],
                "rejection_rule": "generic_negative_or_uncalibrated_cosine_margin",
            }
            p = self.host["host"][8 + 8 * k : 16 + 8 * k]
            frame = frames[int(p[0])]
            category = self.vocab[ids[10]]
            sector = {
                "horizontal": ("left", "center", "right")[p[6]],
                "vertical": ("upper", "middle", "lower")[p[7]],
                "reference_frame": "image_pixels_not_world_axes",
                "method": "mask_median_equal_image_thirds",
            }
            label = {
                "region_id": f"r{len(frame)}",
                "category": category,
                "description": category,
                "kind": "unknown" if category == "unknown" else "object",
            }
            frame.append(
                {
                    "score": float(p.view(np.float32)[1]),
                    "box_xyxy": p[2:6].astype(float).tolist(),
                    "label": label,
                    "matching": match,
                    "image_sector": sector,
                    "valid_mask": masks[k],
                }
            )
        return frames

    def close(self) -> None:
        """Drain the stream and destroy executable graphs before storage is released."""
        with self.torch.cuda.device(self.device):
            self.stream.synchronize()
            while self.execs:
                self._check(self.rt.cudaGraphExecDestroy(self.execs.pop()))
            self.graphs.clear()
            self.roots.clear()
            self.chunks.clear()
