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

"""FastSAM-x + SigLIP2 adapter fulfilling the ``segmenter`` role."""

from __future__ import annotations

import threading
from typing import Any, Callable

import numpy as np

from ruainfer.core.config import ModelConfig
from ruainfer.core.roles import ModelRole
from ruainfer.media.image_io import decode_image_rgb
from ruainfer.models.base import ModelAdapter
from ruainfer.models.fast_perception.options import (
    _cudagraph_options,
    _mask_options,
    _negative_prompts,
    _region_options,
)
from ruainfer.models.fast_perception.torch_backend import PyTorchRegionFrontend
from ruainfer.models.perception_common import (
    DEFAULT_ALLOWED_CATEGORIES,
    decode_bool_mask,
    image_sector,
    mask_to_box_xyxy,
)
from ruainfer.models.registry import register_adapter


@register_adapter("fast_perception")
class FastPerceptionAdapter(ModelAdapter):
    """Segmenter adapter wrapping FastSAM-x + SigLIP2 perception and segmentation."""

    adapter_name = "fast_perception"
    supported_roles = frozenset({ModelRole.SEGMENTER})
    default_capabilities = ("perceive", "segment")

    def __init__(
        self,
        config: ModelConfig,
        *,
        perceive_fn: Callable[
            [str, list[tuple[np.ndarray, np.ndarray]]],
            tuple[list[list[dict[str, Any]]], dict[str, Any]],
        ]
        | None = None,
    ) -> None:
        super().__init__(config)
        self._perceive_fn = perceive_fn
        self._frontend: PyTorchRegionFrontend | None = None
        self._device_session: Any = None
        self._lock = threading.RLock()
        if perceive_fn is not None:
            self._loaded = True

    def load(self) -> None:
        """Lazily initialize FastSAM-x and SigLIP2 on the configured device."""
        with self._lock:
            if self._loaded:
                return
            frontend = PyTorchRegionFrontend(self.config)
            args = self.config.engine_args
            if args.get("naivert", False):
                from ruainfer.models.naivert.session import DeviceSession

                if not frontend.device.startswith("cuda"):
                    raise ValueError("NaiveRT requires CUDA")
                self._device_session = DeviceSession(frontend, args["naivert_library"])
            self._frontend = frontend
            self._loaded = True

    def close(self) -> None:
        """Drain the submitted request before releasing captured models."""
        with self._lock:
            if self._device_session is not None:
                self._device_session.close()
                self._device_session = None
            self._frontend = None
            super().close()

    def describe(self) -> dict[str, Any]:
        """Return adapter metadata and closed-set vocabulary summary."""
        base = super().describe()
        args = self.config.engine_args
        if "include_unknown" in args or "max_regions_per_frame" in args:
            include, limit = _region_options(args)
            base.update(include_unknown=include, max_regions_per_frame=limit)
        vocab = list(
            self.config.engine_args.get(
                "allowed_categories", DEFAULT_ALLOWED_CATEGORIES
            )
        )
        if "negative_prompts" in self.config.engine_args:
            base["negative_prompts"] = _negative_prompts(self.config.engine_args)
        base.update(
            {
                "allowed_categories": vocab,
                "label_policy": str(
                    self.config.engine_args.get("label_policy", "negative_only")
                ),
                "image_size": int(self.config.engine_args.get("image_size", 640)),
            }
        )
        if (
            "max_mask_area_ratio" in self.config.engine_args
            or "mask_nms_iou" in self.config.engine_args
        ):
            area, iou = _mask_options(self.config.engine_args)
            base.update(max_mask_area_ratio=area, mask_nms_iou=iou)
        fastsam_cg, siglip_cg, det_dtype = _cudagraph_options(args)
        base.update(
            fastsam_cudagraph=fastsam_cg,
            siglip_cudagraph=siglip_cg,
            detector_dtype=det_dtype,
        )
        if self._frontend is not None:
            base.update(
                fastsam_graphs=sorted(self._frontend._fastsam_graphs.keys()),
                siglip_graphs=sorted(self._frontend._siglip_graphs.keys()),
            )
        return base

    def perceive(
        self,
        observation_id: str,
        frames: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Run batched perception over observation frames.

        Args:
            observation_id: Unique identifier for the observation batch.
            frames: List of frame dicts with ``rgb`` (or ``rgb_png_b64``) and
                optional ``valid_depth`` boolean mask.

        Returns:
            Dictionary with ``observation_id``, ``frames``, and ``stats``.
        """
        if not isinstance(observation_id, str) or not observation_id:
            raise ValueError("observation_id must be a non-empty string")
        if not isinstance(frames, list) or not frames:
            raise ValueError("frames must be a non-empty list")

        raw_inputs: list[tuple[np.ndarray, np.ndarray | None]] = []
        for item in frames:
            rgb_raw = item.get("rgb", item.get("rgb_png_b64"))
            if rgb_raw is None:
                raise ValueError("each frame requires 'rgb' (or 'rgb_png_b64')")
            rgb = decode_image_rgb(rgb_raw)
            depth_raw = item.get("valid_depth")
            if depth_raw is None:
                valid_depth = None
            else:
                valid_depth = decode_bool_mask(depth_raw, expected_shape=rgb.shape[:2])
            raw_inputs.append((rgb, valid_depth))

        with self._lock:
            if self._perceive_fn is None:
                self.load()
            session = self._device_session
            if session is not None and session.supports(raw_inputs):
                per_frame, stats = session.run(observation_id, raw_inputs)
                return {
                    "observation_id": observation_id,
                    "frames": per_frame,
                    "stats": stats,
                }
            inputs = [
                (
                    rgb,
                    depth if depth is not None else np.ones(rgb.shape[:2], dtype=bool),
                )
                for rgb, depth in raw_inputs
            ]
            if self._perceive_fn is not None:
                per_frame, stats = self._perceive_fn(observation_id, inputs)
            else:
                assert self._frontend is not None
                per_frame, stats = self._frontend.perceive_raw(observation_id, inputs)
                if session is not None:
                    stats["runtime"] = "eager_shape_fallback"

        normalized_frames: list[list[dict[str, Any]]] = []
        for recognized in per_frame:
            regions: list[dict[str, Any]] = []
            for region in recognized:
                mask = np.ascontiguousarray(region["valid_mask"], dtype=bool)
                box = region.get("box_xyxy")
                if box is None:
                    box = mask_to_box_xyxy(mask)
                regions.append(
                    {
                        "score": float(region["score"]),
                        "valid_mask": mask,
                        "box_xyxy": [float(v) for v in box]
                        if box is not None
                        else None,
                        "label": dict(region["label"]),
                        "matching": dict(region.get("matching", {})),
                        "image_sector": dict(
                            region.get("image_sector") or image_sector(mask)
                        ),
                    }
                )
            normalized_frames.append(regions)
        return {
            "observation_id": observation_id,
            "frames": normalized_frames,
            "stats": dict(stats),
        }

    def segment(
        self,
        image: Any,
        *,
        text_prompt: str | None = None,
        point_xy: list[float] | tuple[float, float] | None = None,
        min_score: float = 0.2,
    ) -> dict[str, Any]:
        """Segment one target using unified ``point_xy = [x, y]`` or ``text_prompt``."""
        has_text = isinstance(text_prompt, str) and bool(text_prompt.strip())
        has_point = point_xy is not None
        if has_text == has_point:
            raise ValueError("provide exactly one of text_prompt or point_xy")
        score_thresh = float(min_score)
        if not 0.0 <= score_thresh <= 1.0:
            raise ValueError("min_score must be between 0 and 1")

        rgb = decode_image_rgb(image)
        height, width = int(rgb.shape[0]), int(rgb.shape[1])

        col_idx: int | None = None
        row_idx: int | None = None
        if has_point:
            if not isinstance(point_xy, (list, tuple)) or len(point_xy) != 2:
                raise ValueError("point_xy must be [x, y]")
            x_val, y_val = float(point_xy[0]), float(point_xy[1])
            col_idx = int(round(x_val))
            row_idx = int(round(y_val))
            if not (0 <= col_idx < width and 0 <= row_idx < height):
                raise ValueError(
                    f"point_xy {list(point_xy)} is outside image bounds "
                    f"[{width}, {height}]"
                )

        with self._lock:
            if self._perceive_fn is None:
                self.load()
            session = self._device_session
            use_graph = session is not None and session.supports([(rgb, None)])
            if use_graph:
                position = (
                    row_idx * width + col_idx
                    if row_idx is not None and col_idx is not None
                    else -2
                )
                chosen = session.segment(
                    rgb, position, (text_prompt or "").strip().lower(), score_thresh
                )
        if not use_graph:
            perceived = self.perceive(
                observation_id="segment-single",
                frames=[{"rgb": rgb}],
            )
            regions = perceived["frames"][0]
            chosen: dict[str, Any] | None = None
            if has_point:
                assert col_idx is not None and row_idx is not None
                containing: list[tuple[int, float, dict[str, Any]]] = []
                for region in regions:
                    mask = region["valid_mask"]
                    score = float(region["score"])
                    if score < score_thresh:
                        continue
                    if bool(mask[row_idx, col_idx]):
                        containing.append((int(mask.sum()), -score, region))
                if containing:
                    containing.sort(key=lambda item: (item[0], item[1]))
                    chosen = containing[0][2]
            else:
                prompt_lower = text_prompt.strip().lower()  # type: ignore[union-attr]
                best_key: tuple[float, float] | None = None
                for region in regions:
                    score = float(region["score"])
                    if score < score_thresh:
                        continue
                    label_cat = str(region["label"].get("category", "")).lower()
                    label_desc = str(region["label"].get("description", "")).lower()
                    matching = region.get("matching", {})
                    top3 = matching.get("top3", [])
                    top_cos = float(top3[0]["cosine"]) if top3 else 0.0
                    neg_cos = float(matching.get("negative_max_cosine", 0.0))
                    text_hit = (
                        1.0
                        if prompt_lower in label_cat or prompt_lower in label_desc
                        else 0.0
                    )
                    key = (text_hit, top_cos - neg_cos + score)
                    if text_hit > 0.0 or top_cos > neg_cos:
                        if best_key is None or key > best_key:
                            best_key = key
                            chosen = region

        if chosen is None:
            return {
                "found": False,
                "score": None,
                "box_xyxy": None,
                "mask": None,
                "mask_shape": None,
                "reason": "no matching segmenter mask",
            }
        mask = chosen["valid_mask"]
        box = chosen.get("box_xyxy") or mask_to_box_xyxy(mask)
        return {
            "found": True,
            "score": float(chosen["score"]),
            "box_xyxy": [float(v) for v in box] if box is not None else None,
            "mask": mask,
            "mask_shape": [height, width],
            "reason": None,
        }
