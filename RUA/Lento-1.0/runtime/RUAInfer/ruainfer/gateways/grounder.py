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

"""Pure role-based RPC gateway for the ``grounder`` role."""

from __future__ import annotations

import time
from typing import Any

from ruainfer.core.errors import ConfigError
from ruainfer.core.roles import ModelRole
from ruainfer.gateways.base import RpcRoleGateway, resolve_gateway_image
from ruainfer.models.base import ModelAdapter
from ruainfer.protocol.schemas import GroundResult, VerifyResult
from ruainfer.utils.rpc.rpc import RpcServer


class GrounderGateway(RpcRoleGateway):
    """Gateway exposing ``grounder.describe``, ``grounder.ground``, and ``grounder.verify``."""

    supported_methods = (
        "grounder.describe",
        "grounder.ground",
        "grounder.verify",
    )

    def __init__(self, adapter: ModelAdapter, **kwargs: Any) -> None:
        if adapter.role != ModelRole.GROUNDER:
            raise ConfigError(
                f"GrounderGateway requires role 'grounder', got {adapter.role.value!r}"
            )
        super().__init__(adapter, **kwargs)

    def _register_methods(self, server: RpcServer) -> None:
        server.register("grounder.describe", self.describe)
        server.register("grounder.ground", self.ground)
        server.register("grounder.verify", self.verify)

    def describe(self) -> dict[str, Any]:
        """Return grounder adapter metadata and supported capabilities."""
        return self._adapter.describe()

    def ground(
        self,
        image: Any = None,
        query: str = "",
        *,
        mode: str = "manipulation",
        frame_ref: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Ground ``query`` in ``image`` or ``frame_ref`` and return ``GroundResult``."""
        resolved = resolve_gateway_image(image, frame_ref=frame_ref)
        started = time.perf_counter()
        raw = self._adapter.ground(resolved, query, mode=mode, **kwargs)  # type: ignore[attr-defined]
        latency_ms = (time.perf_counter() - started) * 1000.0
        point_xy = raw.get("point_xy")
        points_xy = raw.get("points_xy") or ([point_xy] if point_xy is not None else [])
        extra = dict(raw.get("extra", {}))
        if "image_size" in raw:
            extra["image_size"] = raw["image_size"]
        if "mode" in raw:
            extra["mode"] = raw["mode"]
        result = GroundResult(
            found=bool(raw.get("found", point_xy is not None)),
            point_xy=point_xy,
            points_xy=points_xy,
            box_xyxy=raw.get("box_xyxy"),
            confidence=float(
                raw.get("confidence", 1.0 if point_xy is not None else 0.0)
            ),
            raw_text=str(raw.get("raw_text", raw.get("answer") or "")),
            latency_ms=float(raw.get("latency_ms", latency_ms)),
            extra=extra,
        )
        return result.to_dict()

    def verify(
        self,
        image: Any = None,
        query: str | None = None,
        point_xy: list[float] | tuple[float, float] | None = None,
        *,
        isolated: bool = False,
        frame_ref: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Verify candidate identity at ``point_xy = [x, y]`` against ``query``."""
        resolved = resolve_gateway_image(image, frame_ref=frame_ref)
        started = time.perf_counter()
        raw = self._adapter.verify(  # type: ignore[attr-defined]
            resolved, query, point_xy=point_xy, isolated=isolated, **kwargs
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        answer = str(raw.get("answer", ""))
        matched = bool(raw.get("match", raw.get("verified", False)))
        extra = dict(raw.get("extra", {}))
        if answer:
            extra["answer"] = answer
        result = VerifyResult(
            match=matched,
            confidence=float(raw.get("confidence", 1.0 if matched else 0.0)),
            point_xy=raw.get("point_xy", point_xy),
            reason=str(raw.get("reason", answer)),
            latency_ms=float(raw.get("latency_ms", latency_ms)),
            extra=extra,
        )
        return result.to_dict()
