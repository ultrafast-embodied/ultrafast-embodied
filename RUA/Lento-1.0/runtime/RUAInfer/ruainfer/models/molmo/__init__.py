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

"""Molmo / Molmo2 model adapter package fulfilling the ``grounder`` role."""

from __future__ import annotations

from ruainfer.media.image_io import decode_image_pil as decode_image_input

from .adapter import MolmoAdapter
from .parsing import parse_point, parse_surface_point, scale_normalized_point
from .prompts import (
    SURFACE_PROMPT_VERSION,
    GroundMode,
    grounding_prompt,
    identity_prompt,
    surface_point_prompt,
)
from .vllm_backend import (
    MolmoSpecWorkerExtension,
    VllmMolmoBackend,
    prepare_max_crops_overlay,
)

__all__ = [
    "GroundMode",
    "MolmoAdapter",
    "MolmoSpecWorkerExtension",
    "SURFACE_PROMPT_VERSION",
    "VllmMolmoBackend",
    "decode_image_input",
    "grounding_prompt",
    "identity_prompt",
    "parse_point",
    "parse_surface_point",
    "prepare_max_crops_overlay",
    "scale_normalized_point",
    "surface_point_prompt",
]
