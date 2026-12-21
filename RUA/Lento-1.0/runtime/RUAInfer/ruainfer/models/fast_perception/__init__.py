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

"""FastSAM-x + SigLIP2 model adapter package fulfilling the ``segmenter`` role."""

from __future__ import annotations

from ruainfer.media.image_io import decode_image_rgb
from ruainfer.models.fast_perception.adapter import FastPerceptionAdapter
from ruainfer.models.fast_perception.options import (
    _cudagraph_options as _cudagraph_options,
)
from ruainfer.models.fast_perception.options import (
    _mask_options as _mask_options,
)
from ruainfer.models.fast_perception.options import (
    _negative_prompts as _negative_prompts,
)
from ruainfer.models.fast_perception.options import (
    _region_options as _region_options,
)
from ruainfer.models.fast_perception.torch_backend import (
    PyTorchRegionFrontend,
)
from ruainfer.models.fast_perception.torch_backend import (
    _select_masks as _select_masks,
)
from ruainfer.models.fast_perception.torch_backend import (
    _unpack_yolo_outputs as _unpack_yolo_outputs,
)
from ruainfer.models.perception_common import (
    DEFAULT_ALLOWED_CATEGORIES,
    NEGATIVE_PROMPTS,
    accepted_label,
    decode_bool_mask,
    encode_bool_mask,
    image_sector,
    mask_to_box_xyxy,
    rank_regions,
    region_crops,
    validate_vocabulary,
)

__all__ = [
    "DEFAULT_ALLOWED_CATEGORIES",
    "FastPerceptionAdapter",
    "NEGATIVE_PROMPTS",
    "PyTorchRegionFrontend",
    "accepted_label",
    "decode_bool_mask",
    "decode_image_rgb",
    "encode_bool_mask",
    "image_sector",
    "mask_to_box_xyxy",
    "rank_regions",
    "region_crops",
    "validate_vocabulary",
]
