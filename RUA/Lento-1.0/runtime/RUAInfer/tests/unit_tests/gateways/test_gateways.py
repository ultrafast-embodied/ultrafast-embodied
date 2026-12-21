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

"""Pure-CPU localhost HTTP tests for RUAInfer role gateways."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from ruainfer.client import (
    AMActorClient,
    CustomRoleClient,
    GrounderClient,
    SegmenterClient,
)
from ruainfer.core.config import ModelConfig
from ruainfer.core.errors import ConfigError, RpcError
from ruainfer.core.roles import ModelRole
from ruainfer.gateways import (
    AMActorGateway,
    CustomGateway,
    GrounderGateway,
    SegmenterGateway,
    create_gateway,
)
from ruainfer.models import FastPerceptionAdapter, MolmoAdapter, QwenVLMAdapter
from ruainfer.models.base import ModelAdapter
from ruainfer.models.fast_perception import image_sector
from ruainfer.protocol.schemas import PerceiveFrame
from ruainfer.utils.rpc.rpc import RpcClient


class _FakeAMActor(ModelAdapter):
    adapter_name = "fake_am"
    supported_roles = frozenset({ModelRole.AM_ACTOR})
    default_capabilities = ("act", "reset")

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        self.reset_count = 0

    def load(self) -> None:
        self._loaded = True

    def describe(self) -> dict[str, Any]:
        return {
            "action_dim": 7,
            "action_horizon": 4,
            "proprio_dim": 8,
            "image_keys": ["agentview"],
            "control_hz": 20.0,
            "capabilities": ["act", "reset"],
        }

    def act(
        self,
        observation: dict[str, Any],
        instruction: str = "",
        session_id: str | None = None,
    ) -> dict[str, Any]:
        del observation, instruction
        return {
            "actions": np.ones((4, 7), dtype=np.float32),
            "horizon": 4,
            "done_prob": 0.1,
            "session_id": session_id,
        }

    def reset(self, *, session_id: str | None = None) -> dict[str, Any]:
        self.reset_count += 1
        return {"ok": True, "session_id": session_id, "resets": self.reset_count}


class _FakeCustom(ModelAdapter):
    adapter_name = "fake_custom"
    supported_roles = frozenset({ModelRole.CUSTOM})
    default_capabilities = ("invoke",)

    def load(self) -> None:
        self._loaded = True

    def invoke(self, action: str, payload: dict[str, Any]) -> dict[str, Any]:
        return {"action": action, "echo": payload}


@pytest.mark.parametrize("codec", ["json", "msgpack"])
def test_grounder_gateway_both_codecs_and_no_legacy_aliases(codec: str) -> None:
    cfg = ModelConfig(
        role=ModelRole.GROUNDER,
        model_id="allenai/Molmo2-8B",
        host="127.0.0.1",
        port=0,
    )

    def fake_gen(image: object, prompt: str, max_tokens: int, skip: bool) -> str:
        del image, max_tokens, skip
        if "Answer yes or no" in prompt or "Is this surface" in prompt:
            return "Yes"
        return '<points coords="1 1 250 750">mug</points>'

    adapter = MolmoAdapter(cfg, generate_fn=fake_gen)
    gw = create_gateway(adapter)
    assert isinstance(gw, GrounderGateway)

    rgb = np.zeros((40, 80, 3), dtype=np.uint8)
    with gw, GrounderClient(gw.url, codec=codec) as client:
        desc = client.describe()
        assert desc["role"] == "grounder"
        g = client.ground(rgb, "mug", mode="surface")
        assert g.found is True
        assert g.point_xy == [20.0, 30.0]

        v = client.verify(rgb, "mug", [20.0, 30.0])
        assert v.match is True
        assert v.point_xy == [20.0, 30.0]

        # Ensure legacy model-named RPC methods are strictly rejected.
        legacy_method = "molmo" + ".ground"
        with pytest.raises(RpcError):
            client.rpc.call(legacy_method, image=rgb, query="mug")


@pytest.mark.parametrize("codec", ["json", "msgpack"])
def test_segmenter_gateway_perceive_and_segment_with_shm(codec: str) -> None:
    cfg = ModelConfig(
        role=ModelRole.SEGMENTER,
        model_id="FastSAM-x+SigLIP2",
        host="127.0.0.1",
        port=0,
    )

    def fake_perceive(
        observation_id: str, items: list[tuple[np.ndarray, np.ndarray]]
    ) -> tuple[list[list[dict[str, Any]]], dict[str, Any]]:
        del observation_id
        frames_out = []
        for _rgb, valid_depth in items:
            m = np.zeros_like(valid_depth, dtype=bool)
            m[4:12, 8:24] = True
            frames_out.append(
                [
                    {
                        "score": 0.92,
                        "valid_mask": m & valid_depth,
                        "label": {
                            "region_id": "r0",
                            "category": "bowl",
                            "description": "bowl",
                            "kind": "object",
                        },
                        "matching": {
                            "top3": [{"label": "bowl", "cosine": 0.88}],
                            "negative_max_cosine": 0.12,
                        },
                        "image_sector": image_sector(m),
                    }
                ]
            )
        return frames_out, {"frontend_seconds": 0.001}

    adapter = FastPerceptionAdapter(cfg, perceive_fn=fake_perceive)
    gw = create_gateway(adapter)
    assert isinstance(gw, SegmenterGateway)

    rgb = np.zeros((24, 32, 3), dtype=np.uint8)
    depth = np.ones((24, 32), dtype=np.float32)

    with (
        gw,
        SegmenterClient(gw.url, codec=codec, enable_shm=(codec == "msgpack")) as client,
    ):
        desc = client.describe()
        assert desc["role"] == "segmenter"

        perceive_res = client.perceive(
            "obs-1",
            [PerceiveFrame(camera_id="agentview", image=rgb, depth=depth)],
        )
        assert perceive_res.observation_id == "obs-1"
        assert perceive_res.labels == ["bowl"]
        assert perceive_res.boxes_xyxy == [[8.0, 4.0, 24.0, 12.0]]
        assert perceive_res.masks is not None
        assert perceive_res.masks.shape == (1, 24, 32)

        seg_res = client.segment(rgb, point_xy=[12.0, 8.0], min_score=0.2)
        assert seg_res.found is True
        assert seg_res.boxes_xyxy == [[8.0, 4.0, 24.0, 12.0]]
        assert seg_res.masks is not None
        assert seg_res.masks.shape == (1, 24, 32)

        # Verify raw dual wire output also includes RPent-compatible frames & mask fields.
        raw_rpc = RpcClient(gw.url, codec=codec, enable_shm=(codec == "msgpack"))
        try:
            raw_perceive = raw_rpc.call(
                "segmenter.perceive",
                observation_id="obs-2",
                frames=[
                    {
                        "camera": "wrist",
                        "rgb": rgb,
                        "valid_depth": np.ones((24, 32), dtype=bool),
                    }
                ],
            )
            assert len(raw_perceive["frames"]) == 1
            assert raw_perceive["frames"][0][0]["label"]["category"] == "bowl"
            assert raw_perceive["frames"][0][0]["valid_mask"].shape == (24, 32)

            legacy_method = "fast_perception" + ".perceive"
            with pytest.raises(RpcError):
                raw_rpc.call(legacy_method, observation_id="obs-3", frames=[])
        finally:
            raw_rpc.close()


def test_am_actor_and_custom_gateways() -> None:
    am_cfg = ModelConfig(role=ModelRole.AM_ACTOR, model_id="fake/vla", port=0)
    custom_cfg = ModelConfig(role=ModelRole.CUSTOM, model_id="fake/svc", port=0)
    am_gw = create_gateway(_FakeAMActor(am_cfg))
    custom_gw = create_gateway(_FakeCustom(custom_cfg))
    assert isinstance(am_gw, AMActorGateway)
    assert isinstance(custom_gw, CustomGateway)

    with am_gw, AMActorClient(am_gw.url, codec="msgpack") as am_client:
        meta = am_client.describe()
        assert meta.action_dim == 7
        pred = am_client.act(
            {"qpos": [0.0] * 8}, instruction="pick bowl", session_id="s1"
        )
        assert pred.actions.shape == (4, 7)
        reset_res = am_client.reset(session_id="s1")
        assert reset_res["ok"] is True

    with custom_gw, CustomRoleClient(custom_gw.url, codec="json") as c_client:
        assert c_client.describe()["role"] == "custom"
        res = c_client.invoke("ping", {"x": 1})
        assert res.ok is True
        assert res.payload["action"] == "ping"


def test_create_gateway_rejects_openai_http_roles() -> None:
    """create_gateway() is strictly for RPC role_worker adapters, not planner/observer."""
    for role in (ModelRole.PLANNER, ModelRole.OBSERVER):
        adapter = QwenVLMAdapter(
            ModelConfig(role=role, model_id="Qwen/Qwen3.8-27B", port=0)
        )
        with pytest.raises(ConfigError, match="RPC role_worker"):
            create_gateway(adapter)
