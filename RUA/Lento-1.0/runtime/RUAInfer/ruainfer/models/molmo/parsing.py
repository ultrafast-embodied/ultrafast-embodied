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

"""Coordinate parsing and pixel scaling helpers for Molmo2 outputs."""

from __future__ import annotations

import re

_COORDS = re.compile(r"<(?:point|points)\b[^>]*\bcoords=[\"']([^\"']+)[\"']", re.I)
_POINT = re.compile(r"[0-9]+[ \t]+([0-9]{3,4})[ \t]+([0-9]{3,4})")
_SINGLE_POINT = re.compile(r"(?:1[ \t]+)?[0-9]+[ \t]+([0-9]{3,4})[ \t]+([0-9]{3,4})")
_SURFACE_POINT = re.compile(r"\s*([0-9]+)\s+([0-9]{1,4})\s+([0-9]{1,4})\s*")


def parse_surface_point(answer: str) -> tuple[float, float] | None:
    """Decode one single-image Molmo2 surface point in normalized ``[0, 1000]`` ``(x, y)``."""
    matches = list(_COORDS.finditer(answer))
    if len(matches) != 1:
        return None
    fields = matches[0].group(1).split()
    if len(fields) == 4 and fields.pop(0) != "1":
        return None
    point = _SURFACE_POINT.fullmatch(" ".join(fields))
    if point is None:
        return None
    x, y = float(point.group(2)), float(point.group(3))
    if not (0.0 <= x <= 1000.0 and 0.0 <= y <= 1000.0):
        return None
    return x, y


def parse_point(
    answer: str, *, require_single: bool = False
) -> tuple[float, float] | None:
    """Decode Molmo2 coordinates in normalized ``[0, 1000]`` ``(x, y)`` = ``(col, row)``."""
    coords = list(_COORDS.finditer(answer))
    if not coords or (require_single and len(coords) != 1):
        return None
    point = (
        _SINGLE_POINT.fullmatch(coords[0].group(1).strip())
        if require_single
        else _POINT.search(coords[0].group(1))
    )
    if point is None:
        return None
    x, y = float(point.group(1)), float(point.group(2))
    if not (0.0 <= x <= 1000.0 and 0.0 <= y <= 1000.0):
        return None
    return x, y


def scale_normalized_point(
    normalized_xy: tuple[float, float],
    width: int,
    height: int,
    *,
    clamp: bool = False,
) -> list[float]:
    """Scale normalized ``[0, 1000]`` ``(x, y)`` to pixel ``[x, y]`` = ``[col, row]``."""
    if width <= 0 or height <= 0:
        raise ValueError(f"image dimensions must be positive, got {(width, height)}")
    x_norm, y_norm = normalized_xy
    x_px = (x_norm / 1000.0) * float(width)
    y_px = (y_norm / 1000.0) * float(height)
    if clamp:
        x_px = max(0.0, min(float(width - 1), x_px))
        y_px = max(0.0, min(float(height - 1), y_px))
    return [float(x_px), float(y_px)]
