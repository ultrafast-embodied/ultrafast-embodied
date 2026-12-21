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

"""Pure role-based RPC gateway for the ``segmenter`` role."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from ruainfer.core.errors import ConfigError
from ruainfer.core.roles import ModelRole
from ruainfer.gateways.base import RpcRoleGateway, resolve_gateway_image
from ruainfer.models.base import ModelAdapter
from ruainfer.models.fast_perception import decode_bool_mask, mask_to_box_xyxy
from ruainfer.protocol.schemas import PerceiveResult, SegmentResult
from ruainfer.utils.rpc.rpc import RpcServer


def _extract_valid_depth(
    frame: dict[str, Any], hw: tuple[int, int]
) -> np.ndarray | None:
    if "valid_depth" in frame and frame["valid_depth"] is not None:
        return decode_bool_mask(frame["valid_depth"], expected_shape=hw)
    depth = frame.get("depth")
    if depth is None:
        return None
    arr = np.asarray(depth)
    if arr.dtype == bool:
        return arr
    if arr.ndim == 3 and arr.shape[-1] == 3:
        return np.isfinite(arr).all(axis=2)
    if arr.ndim == 2:
        return np.isfinite(arr) & (arr > 0)
    raise ValueError(f"unsupported depth shape {arr.shape}")


class SegmenterGateway(RpcRoleGateway):
    """Gateway exposing ``segmenter.describe``, ``segmenter.perceive``, and ``segmenter.segment``."""

    supported_methods = (
        "segmenter.describe",
        "segmenter.perceive",
        "segmenter.segment",
    )

    def __init__(
        self,
        adapter: ModelAdapter,
        *,
        enable_shm_responses: bool = True,
        **kwargs: Any,
    ) -> None:
        if adapter.role != ModelRole.SEGMENTER:
            raise ConfigError(
                f"SegmenterGateway requires role 'segmenter', got {adapter.role.value!r}"
            )
        super().__init__(adapter, enable_shm_responses=enable_shm_responses, **kwargs)

    def _register_methods(self, server: RpcServer) -> None:
        server.tcp_nodelay = bool(
            self._adapter.config.engine_args.get("tcp_nodelay", False)
        )
        server.register("segmenter.describe", self.describe)
        server.register("segmenter.perceive", self.perceive)
        server.register("segmenter.segment", self.segment)

    def describe(self) -> dict[str, Any]:
        """Return segmenter adapter metadata and capabilities."""
        return self._adapter.describe()

    def perceive(
        self,
        observation_id: str,
        frames: list[dict[str, Any]],
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run batched perception over frames, returning unified ``PerceiveResult`` + ``frames``."""
        started = time.perf_counter()
        normalized_inputs: list[dict[str, Any]] = []
        camera_order: list[str] = []
        for idx, frame in enumerate(frames):
            cam_id = str(frame.get("camera_id") or frame.get("camera") or f"cam_{idx}")
            camera_order.append(cam_id)
            raw_img = frame.get("image", frame.get("rgb", frame.get("rgb_png_b64")))
            f_ref = frame.get("frame_ref")
            img = resolve_gateway_image(raw_img, frame_ref=f_ref)
            entry: dict[str, Any] = {"rgb": img, "camera": cam_id}
            if isinstance(img, np.ndarray) and img.ndim >= 2:
                valid_depth = _extract_valid_depth(
                    frame, (int(img.shape[0]), int(img.shape[1]))
                )
                if valid_depth is not None:
                    entry["valid_depth"] = valid_depth
            elif frame.get("valid_depth") is not None:
                entry["valid_depth"] = frame["valid_depth"]
            normalized_inputs.append(entry)

        raw = self._adapter.perceive(observation_id, normalized_inputs, **kwargs)  # type: ignore[attr-defined]
        latency_ms = (time.perf_counter() - started) * 1000.0

        all_masks: list[np.ndarray] = []
        all_boxes: list[list[float]] = []
        all_scores: list[float] = []
        all_labels: list[str] = []
        all_camera_ids: list[str] = []
        wire_frames: list[list[dict[str, Any]]] = []

        for cam_id, regions in zip(camera_order, raw.get("frames", []), strict=True):
            per_frame_regions: list[dict[str, Any]] = []
            for region in regions:
                mask = np.ascontiguousarray(region["valid_mask"], dtype=bool)
                all_masks.append(mask)
                box = (
                    region.get("box_xyxy")
                    or mask_to_box_xyxy(mask)
                    or [0.0, 0.0, 0.0, 0.0]
                )
                score = float(region["score"])
                label_dict = dict(region.get("label", {}))
                category = str(label_dict.get("category", "unknown"))
                all_boxes.append([float(v) for v in box])
                all_scores.append(score)
                all_labels.append(category)
                all_camera_ids.append(cam_id)
                per_frame_regions.append(
                    {
                        "score": score,
                        "valid_mask": mask,
                        "box_xyxy": [float(v) for v in box],
                        "label": label_dict,
                        "matching": dict(region.get("matching", {})),
                        "image_sector": dict(region.get("image_sector", {})),
                    }
                )
            wire_frames.append(per_frame_regions)

        stacked_masks: np.ndarray | None = None
        if all_masks and len({m.shape for m in all_masks}) == 1:
            stacked_masks = np.stack(all_masks, axis=0)

        stats = dict(raw.get("stats", {}))
        result = PerceiveResult(
            observation_id=str(raw.get("observation_id", observation_id)),
            masks=stacked_masks,
            boxes_xyxy=all_boxes,
            scores=all_scores,
            labels=all_labels,
            camera_ids=all_camera_ids,
            latency_ms=latency_ms,
            extra={"stats": stats},
        )
        payload = result.to_dict()
        payload["frames"] = wire_frames
        payload["stats"] = stats
        return payload

    def segment(
        self,
        image: Any = None,
        *,
        text_prompt: str | None = None,
        point_xy: list[float] | tuple[float, float] | None = None,
        box_xyxy: list[float] | tuple[float, float, float, float] | None = None,
        min_score: float = 0.2,
        frame_ref: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Segment target using ``text_prompt``, ``point_xy = [x, y]``, or ``box_xyxy``."""
        started = time.perf_counter()
        resolved = resolve_gateway_image(image, frame_ref=frame_ref)
        resolved_point = point_xy
        if resolved_point is None and text_prompt is None and box_xyxy is not None:
            if len(box_xyxy) != 4:
                raise ValueError(f"box_xyxy must have 4 elements, got {box_xyxy!r}")
            resolved_point = [
                0.5 * (float(box_xyxy[0]) + float(box_xyxy[2])),
                0.5 * (float(box_xyxy[1]) + float(box_xyxy[3])),
            ]

        raw = self._adapter.segment(  # type: ignore[attr-defined]
            resolved,
            text_prompt=text_prompt,
            point_xy=resolved_point,
            min_score=min_score,
            **kwargs,
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        found = bool(raw.get("found", False))
        mask = raw.get("mask")
        mask_2d: np.ndarray | None = None
        masks_arr: np.ndarray | None = None
        if found and mask is not None:
            mask_2d = np.ascontiguousarray(mask, dtype=bool)
            if mask_2d.ndim == 3 and mask_2d.shape[0] == 1:
                masks_arr = mask_2d
                mask_2d = mask_2d[0]
            elif mask_2d.ndim == 2:
                masks_arr = mask_2d[None]
            else:
                masks_arr = mask_2d
        box = raw.get("box_xyxy")
        box_list = [float(v) for v in box] if box is not None else None
        boxes = [box_list] if box_list is not None else []
        score = raw.get("score")
        score_val = float(score) if score is not None else None
        scores = [score_val] if score_val is not None else []
        labels = (
            [str(text_prompt).strip()]
            if found and text_prompt
            else (["object"] if found else [])
        )
        mask_shape = raw.get("mask_shape")
        if mask_shape is None and mask_2d is not None:
            mask_shape = [int(mask_2d.shape[0]), int(mask_2d.shape[1])]
        reason = raw.get("reason")
        extra: dict[str, Any] = {}
        if reason is not None:
            extra["reason"] = str(reason)
        if mask_shape is not None:
            extra["mask_shape"] = list(mask_shape)

        result = SegmentResult(
            found=found,
            masks=masks_arr,
            boxes_xyxy=boxes,
            scores=scores,
            labels=labels,
            latency_ms=latency_ms,
            extra=extra,
        )
        payload = result.to_dict()
        payload["score"] = score_val
        payload["box_xyxy"] = box_list
        payload["mask"] = mask_2d
        payload["mask_shape"] = list(mask_shape) if mask_shape is not None else None
        payload["reason"] = str(reason) if reason is not None else None
        return payload
