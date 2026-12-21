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


"""CPU-only checks for the optional CUDA path and its RPC wiring."""

from types import SimpleNamespace

import numpy as np
import pytest

from ruainfer.core.config import ModelConfig
from ruainfer.core.roles import ModelRole
from ruainfer.gateways.segmenter import SegmenterGateway
from ruainfer.models.fast_perception import adapter as fast_perception
from ruainfer.models.naivert import session


def make_adapter(**args):
    config = ModelConfig(role=ModelRole.SEGMENTER, model_id="test", engine_args=args)
    return fast_perception.FastPerceptionAdapter(config)


def test_default_keeps_eager(monkeypatch):
    calls = []

    def eager(observation, items):
        calls.append(items[0][1])
        return [[]], {}

    monkeypatch.setattr(
        fast_perception,
        "PyTorchRegionFrontend",
        lambda cfg: SimpleNamespace(perceive_raw=eager),
    )
    adapter = make_adapter()
    rgb = np.zeros((512, 512, 3), np.uint8)
    assert adapter.perceive("example", [{"rgb": rgb}])["frames"] == [[]]
    assert calls[0].all()
    assert adapter._device_session is None
    assert not SegmenterGateway(adapter).server.tcp_nodelay


def test_session_selection_and_cleanup(monkeypatch):
    calls = []

    class FakeSession:
        supports = staticmethod(session.DeviceSession.supports)

        def __init__(self, frontend, library):
            calls.append(library)

        def run(self, key, frames):
            assert frames[0][1] is None
            return [[]], {"runtime": "naivert"}

        def segment(self, rgb, pos, prompt, threshold):
            calls.append((pos, prompt, threshold))
            return None

        def close(self):
            calls.append("close")

    monkeypatch.setattr(session, "DeviceSession", FakeSession)
    monkeypatch.setattr(
        fast_perception,
        "PyTorchRegionFrontend",
        lambda cfg: SimpleNamespace(
            device="cuda:0", perceive_raw=lambda key, x: ([[] for _ in x], {})
        ),
    )
    adapter = make_adapter(naivert=True, naivert_library="kernels.so", tcp_nodelay=True)
    assert SegmenterGateway(adapter).server.tcp_nodelay
    rgb = np.zeros((512, 512, 3), np.uint8)
    assert adapter.perceive("example", [{"rgb": rgb}])["stats"]["runtime"] == "naivert"
    for frames in [[{"rgb": rgb[:-1]}], [{"rgb": rgb}] * 3]:
        assert (
            adapter.perceive("other", frames)["stats"]["runtime"]
            == "eager_shape_fallback"
        )
    assert not adapter.segment(rgb, point_xy=[5, 2])["found"]
    assert not adapter.segment(rgb, text_prompt=" Bowl ")["found"]
    adapter.close()
    adapter.close()
    assert calls == ["kernels.so", (1029, "", 0.2), (-2, "bowl", 0.2), "close"]


def test_no_silent_cpu_startup(monkeypatch):
    monkeypatch.setattr(
        fast_perception,
        "PyTorchRegionFrontend",
        lambda cfg: SimpleNamespace(device="cpu"),
    )
    adapter = make_adapter(naivert=True)
    with pytest.raises(ValueError, match="requires CUDA"):
        adapter.load()
    assert not adapter.is_loaded
