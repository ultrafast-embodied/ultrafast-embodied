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

"""Unit tests for v3 ``ruainfer.connect()``, ``EndpointCatalog``, zero-copy SHM RPC, and ``minimal_harness``."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import ruainfer
from ruainfer.client import (
    AMActorClient,
    CustomRoleClient,
    EndpointCatalog,
    GrounderClient,
    OpenAIEndpointHandle,
    SegmenterClient,
    connect,
)
from ruainfer.core import RoleEndpoint, RoleNotFoundError, StackManifest
from ruainfer.core.config import ModelConfig
from ruainfer.core.roles import ModelRole, RoleProtocol
from ruainfer.gateways import GrounderGateway, SegmenterGateway
from ruainfer.media.shm_store import SHM_MEDIA_ROOT_ENV
from ruainfer.models import MolmoAdapter
from ruainfer.models.base import ModelAdapter
from ruainfer.orchestrator.launcher import ManifestHttpServer
from ruainfer.protocol.schemas import (
    ActionPrediction,
    AMModelMeta,
    CustomResult,
    PerceiveFrame,
)
from ruainfer.utils.rpc import RpcServer

REPO_ROOT = Path(__file__).resolve().parents[3]


class _FakeOpenAIServer:
    def __init__(self) -> None:
        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:
                if self.path == "/health":
                    body = json.dumps({"ok": True, "engine": "vllm"}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def root_url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    def __enter__(self) -> _FakeOpenAIServer:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5.0)


class _SpySegmenterAdapter(ModelAdapter):
    adapter_name = "spy_segmenter"
    supported_roles = frozenset({ModelRole.SEGMENTER})
    default_capabilities = ("perceive", "segment")

    def __init__(self, config: ModelConfig, *, tag: str) -> None:
        super().__init__(config)
        self.tag = tag
        self.seen_memmap: list[bool] = []

    def load(self) -> None:
        self._loaded = True

    def perceive(
        self, observation_id: str, frames: list[dict[str, Any]]
    ) -> dict[str, Any]:
        del observation_id
        for frame in frames:
            self.seen_memmap.append(isinstance(frame["rgb"], np.memmap))
        return {
            "frames": [
                [
                    {
                        "score": 0.9,
                        "valid_mask": np.ones(frames[0]["rgb"].shape[:2], dtype=bool),
                        "box_xyxy": [1.0, 2.0, 10.0, 12.0],
                        "label": {
                            "region_id": "r0",
                            "category": self.tag,
                            "description": self.tag,
                            "kind": "object",
                        },
                        "matching": {},
                        "image_sector": {},
                    }
                ]
            ],
            "stats": {},
        }

    def segment(
        self,
        image: np.ndarray,
        *,
        text_prompt: str | None = None,
        point_xy: list[float] | tuple[float, float] | None = None,
        min_score: float = 0.2,
    ) -> dict[str, Any]:
        del text_prompt, point_xy, min_score
        self.seen_memmap.append(isinstance(image, np.memmap))
        h, w = int(image.shape[0]), int(image.shape[1])
        mask = np.zeros((h, w), dtype=bool)
        mask[1:5, 2:6] = True
        return {
            "found": True,
            "mask": mask,
            "box_xyxy": [2.0, 1.0, 6.0, 5.0],
            "score": 0.95,
            "reason": self.tag,
        }


def test_connect_sdk_endpoints_shm_zerocopy_and_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(SHM_MEDIA_ROOT_ENV, str(tmp_path))
    assert ruainfer.connect is connect

    seen_grounder_memmap: list[bool] = []

    def fake_grounder_gen(
        image: object, prompt: str, max_tokens: int, skip: bool
    ) -> str:
        seen_grounder_memmap.append(isinstance(image, np.memmap))
        if "Answer yes or no" in prompt or "Is this surface" in prompt:
            return "Yes"
        return '<points coords="1 1 500 500">cup</points>'

    grounder_adapter = MolmoAdapter(
        ModelConfig(
            role=ModelRole.GROUNDER,
            model_id="allenai/Molmo2-8B",
            port=0,
        ),
        generate_fn=fake_grounder_gen,
    )
    seg_default = _SpySegmenterAdapter(
        ModelConfig(role=ModelRole.SEGMENTER, model_id="FastSAM-x", port=0),
        tag="fastseg",
    )
    seg_sam3 = _SpySegmenterAdapter(
        ModelConfig(role=ModelRole.SEGMENTER, model_id="facebook/sam3", port=0),
        tag="sam3",
    )
    seg_default.load()
    seg_sam3.load()

    shutdown_requests: list[dict[str, Any]] = []

    with (
        _FakeOpenAIServer() as openai_srv,
        GrounderGateway(grounder_adapter) as grounder_gw,
        SegmenterGateway(seg_default) as seg_gw,
        SegmenterGateway(seg_sam3) as sam3_gw,
        RpcServer(role="am_actor") as am_srv,
        RpcServer(role="custom") as custom_srv,
    ):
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
                "am_actor.reset": lambda session_id=None: {"ok": True},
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
            stack="v3-sdk-test",
            hardware="cpu",
            roles={
                "planner": RoleEndpoint(
                    url=openai_srv.root_url,
                    protocol=RoleProtocol.OPENAI_HTTP.value,
                    model_id="Qwen3.8-27B",
                    endpoint_id="qwen27b",
                    capabilities=("chat_completions", "tool_calling"),
                ),
                "observer": RoleEndpoint(
                    url=f"{openai_srv.root_url}/v1",
                    protocol=RoleProtocol.OPENAI_HTTP.value,
                    model_id="Qwen3.8-27B",
                    endpoint_id="qwen27b",
                    capabilities=("chat_completions",),
                ),
                "grounder": RoleEndpoint(
                    url=grounder_gw.url,
                    protocol=RoleProtocol.ROLE_RPC.value,
                    model_id="allenai/Molmo2-8B",
                    endpoint_id="molmo",
                    capabilities=("ground", "ground_surface", "verify"),
                ),
                "segmenter": RoleEndpoint(
                    url=seg_gw.url,
                    protocol=RoleProtocol.ROLE_RPC.value,
                    model_id="FastSAM-x",
                    endpoint_id="fastseg",
                    capabilities=("perceive", "segment"),
                ),
                "segmenter.sam3": RoleEndpoint(
                    url=sam3_gw.url,
                    protocol=RoleProtocol.ROLE_RPC.value,
                    model_id="facebook/sam3",
                    endpoint_id="sam3",
                    capabilities=("segment",),
                ),
                "am_actor": RoleEndpoint(
                    url=am_srv.url,
                    protocol=RoleProtocol.ROLE_RPC.value,
                    model_id="fake-vla",
                    endpoint_id="vla",
                    capabilities=("act", "reset"),
                ),
                "custom": RoleEndpoint(
                    url=custom_srv.url,
                    protocol=RoleProtocol.ROLE_RPC.value,
                    model_id="fake-custom",
                    endpoint_id="custom_ep",
                    capabilities=("invoke",),
                ),
            },
        )

        with ManifestHttpServer(
            manifest,
            host="127.0.0.1",
            port=0,
            on_shutdown=lambda req: (
                shutdown_requests.append(dict(req)) or {"stopped": True}
            ),
            auto_stop_on_shutdown=False,
        ) as gw_srv:
            with ruainfer.connect(gw_srv.url, shm_root=tmp_path) as rua:
                assert isinstance(rua.endpoints, EndpointCatalog)
                assert not hasattr(rua, "evict_kv")
                assert not hasattr(rua, "observations")
                assert not hasattr(rua, "sessions")

                # OpenAI endpoint handles normalize /v1 cleanly
                planner = rua.endpoints.planner
                observer = rua.endpoints.observer
                assert isinstance(planner, OpenAIEndpointHandle)
                assert isinstance(observer, OpenAIEndpointHandle)
                assert planner.base_url == f"{openai_srv.root_url}/v1"
                assert observer.base_url == f"{openai_srv.root_url}/v1"
                assert planner.url == planner.base_url
                assert planner.root_url == openai_srv.root_url
                assert planner.health_url == f"{openai_srv.root_url}/health"
                assert planner.model_id == "Qwen3.8-27B"
                assert planner.endpoint_id == "qwen27b"
                assert planner.capabilities == ("chat_completions", "tool_calling")
                assert planner.health()["ok"] is True
                assert rua.openai_base_url("planner") == planner.base_url
                assert rua.planner_url == planner.base_url
                assert rua.observer_url == observer.base_url

                # Typed RPC handles & variant subscript access
                assert isinstance(rua.endpoints.grounder, GrounderClient)
                assert isinstance(rua.endpoints.segmenter, SegmenterClient)
                sam3 = rua.endpoints["segmenter.sam3"]
                assert isinstance(sam3, SegmenterClient)
                assert sam3.url == sam3_gw.url
                assert sam3.base_url == sam3_gw.url
                assert sam3.model_id == "facebook/sam3"
                assert sam3.endpoint_id == "sam3"
                assert sam3.capabilities == ("segment",)
                assert sam3.health()["ok"] is True

                assert isinstance(rua.endpoints.am_actor, AMActorClient)
                assert isinstance(rua.endpoints.custom, CustomRoleClient)

                # Mapping & missing-role checks
                assert "segmenter.sam3" in rua.endpoints
                assert "segmenter.missing" not in rua.endpoints
                assert set(rua.endpoints.keys()) == set(manifest.roles.keys())
                assert len(dict(rua.endpoints.items())) == len(manifest.roles)
                assert list(rua.endpoints) == list(manifest.roles.keys())
                assert rua.endpoints.get("missing") is None
                with pytest.raises(RoleNotFoundError):
                    _ = rua.endpoints["segmenter.missing"]
                with pytest.raises(RoleNotFoundError):
                    _ = rua.endpoints.nonexistent

                # ShmFrameRef -> RPC sends frame_ref=ref.shm_uri with image=None and resolves via np.memmap
                rgb = np.full((16, 20, 3), 42, dtype=np.uint8)
                ref = rua.shm.put_rgb(rgb)

                sent_calls: list[tuple[str, dict[str, Any]]] = []
                orig_grounder_call = rua.endpoints.grounder.rpc.call
                orig_seg_call = rua.endpoints.segmenter.rpc.call
                orig_sam3_call = sam3.rpc.call

                def _spy(orig: Any) -> Any:
                    def _wrapped(method: str, **kwargs: Any) -> Any:
                        sent_calls.append((method, dict(kwargs)))
                        return orig(method, **kwargs)

                    return _wrapped

                monkeypatch.setattr(
                    rua.endpoints.grounder.rpc, "call", _spy(orig_grounder_call)
                )
                monkeypatch.setattr(
                    rua.endpoints.segmenter.rpc, "call", _spy(orig_seg_call)
                )
                monkeypatch.setattr(sam3.rpc, "call", _spy(orig_sam3_call))

                g_res = rua.endpoints.grounder.ground(ref, "cup")
                assert g_res.found is True
                gs_res = rua.endpoints.grounder.ground_surface(ref, "table")
                assert gs_res.found is True
                v_res = rua.endpoints.grounder.verify(ref, "cup", [10.0, 8.0])
                assert v_res.match is True

                s_res = rua.endpoints.segmenter.segment(ref, text_prompt="cup")
                assert s_res.found is True and s_res.reason == "fastseg"
                sam3_res = sam3.segment(ref, text_prompt="bowl")
                assert sam3_res.found is True and sam3_res.reason == "sam3"

                p_res = rua.endpoints.segmenter.perceive(
                    "obs-shm",
                    [PerceiveFrame(camera_id="wrist", image=ref)],
                )
                assert p_res.labels == ["fastseg"]

                # Confirm wire payloads carried frame_ref=ref.shm_uri and image=None
                assert len(sent_calls) == 6
                for method, kwargs in sent_calls[:5]:
                    assert kwargs["image"] is None, f"{method} must send image=None"
                    assert kwargs["frame_ref"] == ref.shm_uri
                assert sent_calls[5][0] == "segmenter.perceive"
                assert sent_calls[5][1]["frames"][0]["image"] is None
                assert sent_calls[5][1]["frames"][0]["frame_ref"] == ref.shm_uri

                # Confirm server resolved all frames via zero-copy np.memmap
                assert seen_grounder_memmap == [True, True, True]
                assert seg_default.seen_memmap == [True, True]
                assert seg_sam3.seen_memmap == [True]

                # Stack health and admin shutdown via rua.stop()
                health = rua.health()
                assert all(entry["ok"] for entry in health.values())
                stop_res = rua.stop(force=True, timeout_s=5.0)
                assert stop_res["ok"] is True
                assert stop_res["stopped"] is True
                assert shutdown_requests == [{"force": True, "timeout_s": 5.0}]


def test_minimal_harness_sim_only() -> None:
    """examples/minimal_harness.py --sim-only succeeds end-to-end on CPU."""
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "examples" / "minimal_harness.py"),
            "--sim-only",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["mode"] == "sim-only"
    assert payload["success"] is True
    assert payload["turns"] == 4
