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

"""Prompt builders and verification helpers for Molmo2 grounding."""

from __future__ import annotations

from typing import Literal

SURFACE_PROMPT_VERSION = "ruainfer.surface_point_prompt.v1"
GroundMode = Literal["point", "manipulation", "native", "surface"]


def surface_point_prompt(query: str) -> str:
    """Wrap a localization query as a visible surface depth-measurement anchor."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("surface grounding requires a nonempty query")
    return (
        "Point to ONE visible surface point matching this localization request: "
        + query.strip()
        + " Select the requested part/region, not merely the object's visual center. "
        "The point is a depth-measurement anchor, NOT a final gripper pose or an "
        "empty-space waypoint. Do not add approach or height offsets. Do not "
        "substitute the rim, another object, or the robot for a hidden target. "
        "If the requested surface cannot be identified, return no point. "
        "Return one point only, or none. Do not claim collision safety."
    )


def grounding_prompt(query: str, *, mode: GroundMode = "manipulation") -> str:
    """Build the Molmo2 prompt for ``manipulation``, ``native``, or ``surface`` mode."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("ground requires a non-empty query")
    if mode in {"point", "manipulation"}:
        return (
            f"Point to {cleaned} in this robot camera image. Choose the final "
            "safe manipulation point yourself, on visible object surface and "
            "away from edges. Return one point only."
        )
    if mode == "native":
        return f"Point to {cleaned.rstrip('.')}."
    if mode == "surface":
        return surface_point_prompt(cleaned)
    raise ValueError(
        f"grounding mode must be manipulation, native, or surface; got {mode!r}"
    )


def identity_prompt(query: str | None, *, isolated: bool = False) -> str:
    """Build the visual verification prompt for a grounded candidate region."""
    if query is None and not isolated:
        return (
            "Read the visible packaging. What product is it? Give its product name "
            "and any brand or words you can make out. Use only this image. "
            "If the product cannot be identified, answer unknown."
        )
    if query is None:
        return (
            "What object is shown on the gray background? Give its specific common name "
            "in one short noun phrase. If its identity cannot be seen, answer unknown."
        )
    if isolated:
        return (
            f"Look at the isolated object on the gray background. Can you visually "
            f"identify it as {query}? Answer yes only if the visible appearance "
            "identifies the target. If it is a different object, too blurry, or "
            "ambiguous, answer no. Answer yes or no."
        )
    return (
        "The left image isolates a measured surface. The right shows the same "
        f"surface with its surroundings. Is this surface part of {query}? "
        "Use visible shape, color and context. Answer yes or no."
    )


def is_verified_answer(answer: str, query: str | None) -> bool:
    """Interpret Molmo2's verification answer string into a boolean decision."""
    cleaned = answer.strip().lower()
    if query is None:
        return cleaned not in {"", "unknown", "no"}
    return cleaned.startswith("yes")
