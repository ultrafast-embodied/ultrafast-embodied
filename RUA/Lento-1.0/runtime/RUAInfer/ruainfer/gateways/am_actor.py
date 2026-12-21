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

"""Pure role-based RPC gateway for the reserved ``am_actor`` role."""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

from ruainfer.core.errors import ConfigError
from ruainfer.core.roles import ModelRole
from ruainfer.gateways.base import RpcRoleGateway
from ruainfer.models.base import ModelAdapter
from ruainfer.protocol.schemas import ActionPrediction, AMModelMeta
from ruainfer.utils.rpc.rpc import RpcServer


class AMActorGateway(RpcRoleGateway):
    """Gateway exposing ``am_actor.describe``, ``am_actor.act``, and ``am_actor.reset``."""

    supported_methods = (
        "am_actor.describe",
        "am_actor.act",
        "am_actor.reset",
    )

    def __init__(
        self,
        adapter: ModelAdapter,
        *,
        enable_shm_responses: bool = True,
        **kwargs: Any,
    ) -> None:
        if adapter.role != ModelRole.AM_ACTOR:
            raise ConfigError(
                f"AMActorGateway requires role 'am_actor', got {adapter.role.value!r}"
            )
        super().__init__(adapter, enable_shm_responses=enable_shm_responses, **kwargs)

    def _register_methods(self, server: RpcServer) -> None:
        server.register("am_actor.describe", self.describe)
        server.register("am_actor.act", self.act)
        server.register("am_actor.reset", self.reset)

    def describe(self) -> dict[str, Any]:
        """Return action-model metadata conforming to ``AMModelMeta``."""
        raw = self._adapter.describe()
        meta = AMModelMeta(
            role="am_actor",
            action_dim=int(raw.get("action_dim", 0)),
            action_horizon=int(raw.get("action_horizon", 1)),
            proprio_dim=int(raw.get("proprio_dim", 0)),
            image_keys=[str(k) for k in raw.get("image_keys", [])],
            control_hz=float(raw.get("control_hz", 0.0)),
            capabilities=[
                str(c) for c in raw.get("capabilities", self._adapter.capabilities)
            ],
            extra=dict(raw.get("extra", {})),
        )
        return meta.to_dict()

    def act(
        self,
        observation: Mapping[str, Any],
        instruction: str = "",
        *,
        session_id: str | None = None,
        window_length: int | None = None,
        stride: int = 1,
        camera: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run action prediction on ``observation`` and optional history window."""
        started = time.perf_counter()
        act_fn = getattr(self._adapter, "act", None)
        if act_fn is None:
            raise NotImplementedError(
                f"adapter {self._adapter.adapter_name!r} does not implement act()"
            )
        obs_dict = dict(observation)
        raw = act_fn(
            obs_dict,
            instruction=instruction,
            session_id=session_id,
            **kwargs,
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        if isinstance(raw, ActionPrediction):
            return raw.to_dict()
        pred = ActionPrediction(
            actions=raw.get("actions", []),
            horizon=int(raw.get("horizon", 1)),
            done_prob=float(raw.get("done_prob", 0.0)),
            session_id=raw.get("session_id", session_id),
            latency_ms=float(raw.get("latency_ms", latency_ms)),
            extra=dict(raw.get("extra", {})),
        )
        return pred.to_dict()

    def reset(self, *, session_id: str | None = None) -> dict[str, Any]:
        """Reset episode-local action buffers on the adapter."""
        reset_fn = getattr(self._adapter, "reset", None)
        if reset_fn is None:
            return {"ok": True, "session_id": session_id}
        res = reset_fn(session_id=session_id)
        return dict(res) if isinstance(res, Mapping) else {"ok": bool(res)}
