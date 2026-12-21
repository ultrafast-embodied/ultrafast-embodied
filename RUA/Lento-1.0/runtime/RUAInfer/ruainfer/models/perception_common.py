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

"""Shared perception helpers for segmenter adapters (``fast_perception``, ``sam3``)."""

from __future__ import annotations

import base64
import zlib
from typing import Any

import numpy as np

NEGATIVE_PROMPTS: tuple[str, ...] = (
    "a photo of a robot arm.",
    "a photo of a robot gripper.",
    "a photo of an empty background.",
)

DEFAULT_ALLOWED_CATEGORIES: tuple[str, ...] = (
    "table",
    "counter",
    "cabinet",
    "drawer",
    "handle",
    "stove",
    "sink",
    "cup",
    "bowl",
    "plate",
    "bottle",
    "box",
    "unknown",
)


def validate_vocabulary(
    allowed_categories: list[str] | tuple[str, ...] | None,
    *,
    max_categories: int = 64,
) -> list[str] | None:
    """Validate an operator-owned closed-set vocabulary containing ``unknown``."""
    if allowed_categories is None:
        return None
    items = list(allowed_categories)
    if (
        not 1 <= len(items) <= max_categories
        or any(
            not isinstance(s, str)
            or not 1 <= len(s) <= 80
            or s != s.strip()
            or any(ord(c) < 32 for c in s)
            for s in items
        )
        or len(set(items)) != len(items)
        or "unknown" not in items
    ):
        raise ValueError(
            f"allowed_categories requires 1-{max_categories} unique short labels "
            "including 'unknown'"
        )
    return items


def region_crops(
    rgb: np.ndarray,
    masks: list[np.ndarray],
    *,
    style: str = "masked_gray",
    padding: int = 8,
) -> list[Any]:
    """Crop each binary mask from ``rgb``; ``masked_gray`` fills outside with 127."""
    from PIL import Image

    if style not in {"bbox", "masked_gray"} or padding < 0:
        raise ValueError("invalid region crop configuration")
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("RGB must be HxWx3 uint8")
    crops: list[Any] = []
    for mask in masks:
        if mask.dtype != bool or mask.shape != rgb.shape[:2] or not mask.any():
            raise ValueError("nonempty boolean mask must align with RGB")
        rows, cols = np.where(mask)
        left = max(0, int(cols.min()) - padding)
        top = max(0, int(rows.min()) - padding)
        right = min(rgb.shape[1], int(cols.max()) + padding + 1)
        bottom = min(rgb.shape[0], int(rows.max()) + padding + 1)
        crop = rgb[top:bottom, left:right].copy()
        if style == "masked_gray":
            crop[~mask[top:bottom, left:right]] = 127
        crops.append(Image.fromarray(crop))
    return crops


def rank_regions(
    scores: np.ndarray,
    labels: list[str],
    *,
    reject_margin: float = 0.02,
) -> list[dict[str, Any]]:
    """Rank positive categories against distractor prompts with rejection margins."""
    if not labels or len(labels) != len(set(labels)) or "unknown" in labels:
        raise ValueError("labels must be unique non-unknown categories")
    if (
        scores.ndim != 2
        or scores.shape[1] < len(labels)
        or not np.isfinite(scores).all()
        or reject_margin < 0
    ):
        raise ValueError("invalid score matrix or reject margin")
    result: list[dict[str, Any]] = []
    for row in scores:
        order = np.argsort(-row[: len(labels)], kind="stable")
        best = int(order[0])
        second = float(row[order[1]]) if len(order) > 1 else -1.0
        negative = float(row[len(labels) :].max()) if len(row) > len(labels) else -1.0
        margin = float(row[best]) - max(second, negative)
        rejected = negative >= float(row[best]) or margin < reject_margin
        result.append(
            {
                "closed_set_label": labels[best],
                "category": "unknown" if rejected else labels[best],
                "cosine_margin": margin,
                "negative_max_cosine": negative,
                "top3": [
                    {"label": labels[int(i)], "cosine": float(row[int(i)])}
                    for i in order[:3]
                ],
                "rejection_rule": "generic_negative_or_uncalibrated_cosine_margin",
            }
        )
    return result


def accepted_label(row: dict[str, Any], policy: str) -> str:
    """Resolve final label from raw matching row and configured rejection policy."""
    if policy == "margin":
        return str(row["category"])
    if policy == "negative_only":
        return (
            str(row["closed_set_label"])
            if row["top3"][0]["cosine"] > row["negative_max_cosine"]
            else "unknown"
        )
    raise ValueError(f"unknown label policy: {policy!r}")


def image_sector(mask: np.ndarray) -> dict[str, str]:
    """Compute coarse image-plane bearing using mask pixel medians."""
    rows, cols = np.where(mask)
    if not len(rows):
        raise ValueError("cannot assign a bearing to an empty mask")
    x = float(np.median(cols) / mask.shape[1])
    y = float(np.median(rows) / mask.shape[0])
    return {
        "horizontal": ("left", "center", "right")[min(2, int(x * 3))],
        "vertical": ("upper", "middle", "lower")[min(2, int(y * 3))],
        "reference_frame": "image_pixels_not_world_axes",
        "method": "mask_median_equal_image_thirds",
    }


def mask_to_box_xyxy(mask: np.ndarray) -> list[float] | None:
    """Compute unified ``box_xyxy = [x1, y1, x2, y2]`` from a 2D boolean mask."""
    rows, cols = np.where(mask)
    if not len(rows):
        return None
    return [
        float(cols.min()),
        float(rows.min()),
        float(cols.max() + 1),
        float(rows.max() + 1),
    ]


def encode_bool_mask(mask: np.ndarray) -> dict[str, Any]:
    """Compactly encode a 2D boolean mask for JSON fallback payloads."""
    arr = np.ascontiguousarray(mask, dtype=bool)
    if arr.ndim != 2:
        raise ValueError(f"expected 2D boolean mask, got shape {arr.shape}")
    packed = np.packbits(arr.reshape(-1), bitorder="little")
    compressed = zlib.compress(packed.tobytes(), level=1)
    return {
        "shape": [int(arr.shape[0]), int(arr.shape[1])],
        "b64": base64.b64encode(compressed).decode("ascii"),
    }


def decode_bool_mask(
    payload: Any,
    *,
    expected_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Decode either an ndarray or packed dict into a 2D boolean mask."""
    if isinstance(payload, np.ndarray):
        arr = np.ascontiguousarray(payload, dtype=bool)
        if arr.ndim != 2:
            raise ValueError(f"expected 2D mask ndarray, got shape {arr.shape}")
        if expected_shape is not None and arr.shape != expected_shape:
            raise ValueError(
                f"mask shape {arr.shape} differs from expected {expected_shape}"
            )
        return arr
    if not isinstance(payload, dict) or "shape" not in payload or "b64" not in payload:
        raise ValueError(
            "bool mask payload must be an ndarray or {'shape', 'b64'} dict"
        )
    shape = payload["shape"]
    if (
        not isinstance(shape, (list, tuple))
        or len(shape) != 2
        or any(
            isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0
            for dim in shape
        )
    ):
        raise ValueError(f"bool mask shape must be two positive ints, got {shape!r}")
    h, w = int(shape[0]), int(shape[1])
    if expected_shape is not None and (h, w) != expected_shape:
        raise ValueError(
            f"bool mask shape {(h, w)} differs from expected shape {expected_shape}"
        )
    expected_nbytes = (h * w + 7) // 8
    compressed = base64.b64decode(str(payload["b64"]).encode("ascii"))
    raw = zlib.decompress(compressed)
    if len(raw) != expected_nbytes:
        raise ValueError(
            f"bool mask decompressed length mismatch: expected {expected_nbytes}, "
            f"got {len(raw)}"
        )
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")
    return bits[: h * w].reshape((h, w)).astype(bool)


def filter_and_cap_regions(
    regions: list[dict[str, Any]],
    *,
    include_unknown: bool,
    max_regions_per_frame: int,
) -> list[dict[str, Any]]:
    """Select one frame's matches. Zero disables the cap. Preserve ties in detector order."""
    if include_unknown and not max_regions_per_frame:
        return regions
    kept = [
        r for r in regions if include_unknown or r["label"]["category"] != "unknown"
    ]
    if 0 < max_regions_per_frame < len(kept):
        kept.sort(
            key=lambda r: (r["matching"]["cosine_margin"], r["score"]), reverse=True
        )
        kept = kept[:max_regions_per_frame]
    return [
        {**r, "label": {**r["label"], "region_id": f"r{i}"}} for i, r in enumerate(kept)
    ]
