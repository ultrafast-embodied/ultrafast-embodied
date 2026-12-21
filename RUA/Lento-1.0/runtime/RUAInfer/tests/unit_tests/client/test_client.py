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

"""Unit tests for ``ruainfer.client`` discovery and role clients."""

from __future__ import annotations

import numpy as np
import pytest

from ruainfer.client import RUAInferClient
from ruainfer.core import MANIFEST_PATH, RoleEndpoint, RoleNotFoundError, StackManifest
from ruainfer.protocol import (
    ActionPrediction,
    AMModelMeta,
    CustomResult,
    GroundResult,
    PerceiveFrame,
    PerceiveResult,
    SegmentResult,
    VerifyResult,
)
from ruainfer.utils.rpc import RpcServer


def test_client_manifest_discovery_and_role_calls() -> None:
    with (
        RpcServer(role="grounder") as grounder_srv,
        RpcServer(role="segmenter") as segmenter_srv,
        RpcServer(role="am_actor") as am_srv,
        RpcServer(role="custom") as custom_srv,
    ):
        grounder_srv.register_many(
            {
                "grounder.describe": lambda: {"capabilities": ["point", "verify"]},
                "grounder.ground": lambda image, query, mode="point": GroundResult(
                    found=True, point_xy=[12.0, 34.0], raw_text=query
                ).to_dict(),
                "grounder.verify": lambda image, query, point_xy: VerifyResult(
                    match=True, confidence=0.9, point_xy=point_xy
                ).to_dict(),
            }
        )
        segmenter_srv.register_many(
            {
                "segmenter.describe": lambda: {"capabilities": ["perceive", "segment"]},
                "segmenter.perceive": lambda observation_id, frames: PerceiveResult(
                    observation_id=observation_id,
                    boxes_xyxy=[[1, 2, 10, 20]],
                    scores=[0.95],
                    labels=["bowl"],
                    camera_ids=[f["camera_id"] for f in frames],
                ).to_dict(),
                "segmenter.segment": lambda image, text_prompt=None, point_xy=None, min_score=0.2: (
                    SegmentResult(
                        found=True,
                        masks=np.ones((1, 16, 16), dtype=bool),
                        boxes_xyxy=[[2, 3, 12, 14]],
                        scores=[0.9],
                        labels=[text_prompt or "target"],
                    ).to_dict()
                ),
            }
        )
        am_srv.register_many(
            {
                "am_actor.describe": lambda: AMModelMeta(
                    action_dim=7, action_horizon=4
                ).to_dict(),
                "am_actor.act": lambda observation, instruction="", session_id=None: (
                    ActionPrediction(
                        actions=np.ones((4, 7), dtype=np.float32),
                        horizon=4,
                        session_id=session_id,
                    ).to_dict()
                ),
                "am_actor.reset": lambda session_id=None: {
                    "ok": True,
                    "session_id": session_id,
                },
            }
        )
        custom_srv.register_many(
            {
                "custom.describe": lambda: {"actions": ["ping"]},
                "custom.invoke": lambda action, payload=None: CustomResult(
                    ok=True, payload={"action": action, **(payload or {})}
                ).to_dict(),
            }
        )

        manifest = StackManifest(
            stack="lento",
            hardware="a800",
            roles={
                "grounder": RoleEndpoint(url=grounder_srv.url, protocol="role_rpc"),
                "segmenter": RoleEndpoint(url=segmenter_srv.url, protocol="role_rpc"),
                "am_actor": RoleEndpoint(url=am_srv.url, protocol="role_rpc"),
                "custom": RoleEndpoint(url=custom_srv.url, protocol="role_rpc"),
            },
        )
        grounder_srv.register_get(MANIFEST_PATH, lambda: (200, manifest.to_dict()))

        with RUAInferClient.from_url(grounder_srv.url) as client:
            assert client.manifest.stack == "lento"
            assert client.has_role("grounder")
            assert client.planner_url is None

            img = np.zeros((32, 32, 3), dtype=np.uint8)
            gr = client.grounder.ground(img, "blue bowl")
            assert gr.found is True and gr.point_xy == [12.0, 34.0]

            vr = client.grounder.verify(img, "blue bowl", [12.0, 34.0])
            assert vr.match is True

            pr = client.segmenter.perceive(
                "obs-42", [PerceiveFrame(camera_id="wrist", image=img)]
            )
            assert pr.camera_ids == ["wrist"]

            sr = client.segmenter.segment(img, point_xy=[5.0, 6.0])
            assert (
                sr.found is True
                and sr.masks is not None
                and sr.masks.shape == (1, 16, 16)
            )

            meta = client.am_actor.describe()
            assert meta.action_dim == 7
            act = client.am_actor.act({"state": [0.0] * 7}, "pick", session_id="s1")
            assert act.actions.shape == (4, 7)
            assert client.am_actor.reset(session_id="s1")["ok"] is True

            cr = client.custom.invoke("ping", {"n": 1})
            assert cr.payload == {"action": "ping", "n": 1}

            health = client.health()
            assert all(entry["ok"] for entry in health.values())


def test_client_direct_urls_missing_role() -> None:
    with RUAInferClient.from_urls(planner_url="http://127.0.0.1:8000/v1") as client:
        assert client.planner_url == "http://127.0.0.1:8000/v1"
        with pytest.raises(RoleNotFoundError):
            _ = client.grounder
