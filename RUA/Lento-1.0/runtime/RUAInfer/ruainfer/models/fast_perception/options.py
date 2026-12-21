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

"""Configuration option parsers and validators for ``fast_perception``."""

from __future__ import annotations

from typing import Any

from ruainfer.models.perception_common import NEGATIVE_PROMPTS


def _negative_prompts(args: dict[str, Any]) -> list[str]:
    prompts = args.get("negative_prompts", NEGATIVE_PROMPTS)
    if (
        not isinstance(prompts, (list, tuple))
        or not prompts
        or not all(isinstance(prompt, str) and prompt.strip() for prompt in prompts)
    ):
        raise ValueError(
            "negative_prompts must be a non-empty sequence of non-blank strings"
        )
    return list(prompts)


def _region_options(args: dict[str, Any]) -> tuple[bool, int]:
    include = args.get("include_unknown", True)
    limit = args.get("max_regions_per_frame", 0)
    if not isinstance(include, bool):
        raise ValueError("include_unknown must be a boolean")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("max_regions_per_frame must be a non-negative integer")
    return include, limit


def _mask_options(args: dict[str, Any]) -> tuple[float, float]:
    area = args.get("max_mask_area_ratio", 1.0)
    iou = args.get("mask_nms_iou", 1.0)
    for key, value in (("max_mask_area_ratio", area), ("mask_nms_iou", iou)):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not 0 <= value <= 1
        ):
            raise ValueError(f"{key} must be a number between 0 and 1")
    if area == 0:
        raise ValueError("max_mask_area_ratio must be positive")
    return area, iou


def _cudagraph_options(args: dict[str, Any]) -> tuple[bool, bool, str]:
    det_dtype = str(args.get("detector_dtype", "fp16")).lower()
    if det_dtype not in {"fp16", "bf16"}:
        raise ValueError("detector_dtype must be 'fp16' or 'bf16'")
    fastsam_cg = args.get("fastsam_cudagraph", False)
    siglip_cg = args.get("siglip_cudagraph", False)
    for key, val in (
        ("fastsam_cudagraph", fastsam_cg),
        ("siglip_cudagraph", siglip_cg),
    ):
        if not isinstance(val, bool):
            raise ValueError(f"{key} must be a boolean")
    return fastsam_cg, siglip_cg, det_dtype
