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

"""CUDA graph option validation, submodule layout, and metadata tests."""

import pytest

from ruainfer.core.config import ModelConfig
from ruainfer.core.roles import ModelRole
from ruainfer.models.fast_perception import FastPerceptionAdapter
from ruainfer.models.fast_perception.adapter import (
    FastPerceptionAdapter as AdapterFromSubmodule,
)
from ruainfer.models.fast_perception.options import _cudagraph_options
from ruainfer.models.fast_perception.torch_backend import (
    PyTorchRegionFrontend,
    _unpack_yolo_outputs,
)


def test_cudagraph_options_defaults_and_validation() -> None:
    assert _cudagraph_options({}) == (False, False, "fp16")
    assert _cudagraph_options(
        {"fastsam_cudagraph": True, "siglip_cudagraph": True, "detector_dtype": "bf16"}
    ) == (True, True, "bf16")

    for bad in (
        {"fastsam_cudagraph": "true"},
        {"siglip_cudagraph": 1},
        {"detector_dtype": "fp32"},
    ):
        with pytest.raises(ValueError):
            _cudagraph_options(bad)


def test_unpack_yolo_outputs_and_describe_cudagraph_fields() -> None:
    assert FastPerceptionAdapter is AdapterFromSubmodule
    assert PyTorchRegionFrontend is not None
    assert _unpack_yolo_outputs(("preds", "protos")) == ("preds", "protos")
    assert _unpack_yolo_outputs(("preds", ("x", "mc", "protos"))) == ("preds", "protos")
    assert _unpack_yolo_outputs((("preds", "protos"), "extra")) == ("preds", "protos")

    cfg = ModelConfig(
        role=ModelRole.SEGMENTER,
        model_id="FastSAM-x+SigLIP2",
        engine_args={
            "fastsam_cudagraph": True,
            "siglip_cudagraph": True,
            "detector_dtype": "fp16",
        },
    )
    adapter = FastPerceptionAdapter(
        cfg, perceive_fn=lambda obs_id, items: ([[] for _ in items], {})
    )
    desc = adapter.describe()
    assert desc["fastsam_cudagraph"] is True
    assert desc["siglip_cudagraph"] is True
    assert desc["detector_dtype"] == "fp16"
