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

"""Pure role-based RPC gateway for the reserved ``custom`` role."""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

from ruainfer.core.errors import ConfigError
from ruainfer.core.roles import ModelRole
from ruainfer.gateways.base import RpcRoleGateway
from ruainfer.models.base import ModelAdapter
from ruainfer.protocol.schemas import CustomResult
from ruainfer.utils.rpc.rpc import RpcServer


class CustomGateway(RpcRoleGateway):
    """Gateway exposing ``custom.describe`` and ``custom.invoke``."""

    supported_methods = (
        "custom.describe",
        "custom.invoke",
    )

    def __init__(self, adapter: ModelAdapter, **kwargs: Any) -> None:
        if adapter.role != ModelRole.CUSTOM:
            raise ConfigError(
                f"CustomGateway requires role 'custom', got {adapter.role.value!r}"
            )
        super().__init__(adapter, **kwargs)

    def _register_methods(self, server: RpcServer) -> None:
        server.register("custom.describe", self.describe)
        server.register("custom.invoke", self.invoke)

    def describe(self) -> dict[str, Any]:
        """Return custom role adapter metadata."""
        return self._adapter.describe()

    def invoke(
        self,
        action: str,
        payload: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Invoke a custom action on the adapter and return ``CustomResult`` dict."""
        started = time.perf_counter()
        invoke_fn = getattr(self._adapter, "invoke", None)
        if invoke_fn is None:
            raise NotImplementedError(
                f"adapter {self._adapter.adapter_name!r} does not implement invoke()"
            )
        raw = invoke_fn(action, dict(payload or {}), **kwargs)
        latency_ms = (time.perf_counter() - started) * 1000.0
        if isinstance(raw, CustomResult):
            return raw.to_dict()
        if isinstance(raw, Mapping) and {"ok", "payload"}.issubset(raw.keys()):
            res = CustomResult.from_dict(raw)
            if not res.latency_ms:
                res.latency_ms = latency_ms
            return res.to_dict()
        return CustomResult(
            ok=True,
            payload=dict(raw) if isinstance(raw, Mapping) else {"value": raw},
            latency_ms=latency_ms,
        ).to_dict()
