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

"""Base abstractions for role-based RUAInfer RPC gateways."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar

from ruainfer.core.errors import ConfigError
from ruainfer.core.manifest import RoleEndpoint
from ruainfer.core.roles import OPENAI_HTTP_ROLES, ModelRole, RoleProtocol
from ruainfer.media.image_io import decode_image_rgb
from ruainfer.media.shm_store import (
    ShmMediaStore,
    get_default_shm_store,
    is_shm_media_uri,
    parse_frame_ref,
)
from ruainfer.models.base import ModelAdapter
from ruainfer.utils.rpc.rpc import RpcServer


def resolve_gateway_image(
    image: Any,
    *,
    frame_ref: str | None = None,
    shm_store: ShmMediaStore | None = None,
) -> Any:
    """Resolve ``frame_ref``, ``shm://``, ``file:///dev/shm/...``, or encoded image to RGB ndarray."""
    store = shm_store if shm_store is not None else get_default_shm_store()

    if frame_ref is not None:
        return store.resolve_rgb(frame_ref)

    parsed_ref = parse_frame_ref(image)
    if parsed_ref is not None:
        return store.resolve_rgb(image)

    if is_shm_media_uri(image):
        return store.resolve_rgb(image)

    if image is None:
        raise ValueError("either 'image' or 'frame_ref' must be provided")
    if isinstance(image, (bytes, bytearray, memoryview, str, Mapping)):
        return decode_image_rgb(image)
    return image


class RoleGateway(ABC):
    """Abstract base class binding a ``ModelAdapter`` to a wire protocol endpoint."""

    protocol: ClassVar[RoleProtocol] = RoleProtocol.ROLE_RPC
    supported_methods: ClassVar[tuple[str, ...]] = ()

    def __init__(
        self,
        adapter: ModelAdapter,
        *,
        host: str | None = None,
        port: int | None = None,
        unix_socket: str | Path | None = None,
    ) -> None:
        self._adapter = adapter
        self._host = host if host is not None else adapter.config.host
        self._port = port if port is not None else adapter.config.port
        self._unix_socket = (
            str(unix_socket) if unix_socket is not None else adapter.config.unix_socket
        )

    @property
    def adapter(self) -> ModelAdapter:
        """Return the underlying model adapter."""
        return self._adapter

    @property
    def role(self) -> ModelRole:
        """Return the logical role exposed by this gateway."""
        return self._adapter.role

    @property
    @abstractmethod
    def url(self) -> str:
        """Return the bound endpoint URL."""

    @abstractmethod
    def start(self) -> RoleGateway:
        """Start serving requests in a background thread."""

    @abstractmethod
    def stop(self) -> None:
        """Stop serving requests and release resources."""

    def health(self) -> dict[str, Any]:
        """Return health status payload for ``GET /health``."""
        return self._adapter.health()

    def role_endpoint(self) -> RoleEndpoint:
        """Build a ``RoleEndpoint`` entry for ``StackManifest`` publication."""
        return RoleEndpoint(
            url=self.url,
            protocol=self.protocol.value,
            model_id=self._adapter.model_id,
            capabilities=self._adapter.capabilities,
            extra={
                "adapter": self._adapter.adapter_name,
                "methods": list(self.supported_methods),
            },
        )

    def __enter__(self) -> RoleGateway:
        return self.start()

    def __exit__(self, *_: object) -> None:
        self.stop()


class RpcRoleGateway(RoleGateway):
    """Role gateway backed by RUAInfer's dual-codec ``RpcServer``."""

    protocol: ClassVar[RoleProtocol] = RoleProtocol.ROLE_RPC

    def __init__(
        self,
        adapter: ModelAdapter,
        *,
        host: str | None = None,
        port: int | None = None,
        unix_socket: str | Path | None = None,
        enable_shm_responses: bool = False,
    ) -> None:
        super().__init__(adapter, host=host, port=port, unix_socket=unix_socket)
        self._server = RpcServer(
            role=adapter.role.value,
            host=self._host,
            port=self._port,
            unix_socket=self._unix_socket,
            enable_shm_responses=enable_shm_responses,
            health_callback=self.health,
        )
        self._register_methods(self._server)

    @abstractmethod
    def _register_methods(self, server: RpcServer) -> None:
        """Register pure role-namespaced RPC handlers on ``server``."""

    @property
    def server(self) -> RpcServer:
        """Return the underlying ``RpcServer``."""
        return self._server

    @property
    def url(self) -> str:
        """Return the bound RPC server URL."""
        return self._server.url

    def start(self) -> RpcRoleGateway:
        """Start the RPC server."""
        self._server.start()
        return self

    def stop(self) -> None:
        """Stop the RPC server."""
        self._server.stop()


def create_gateway(adapter: ModelAdapter, **kwargs: Any) -> RoleGateway:
    """Instantiate the appropriate ``RpcRoleGateway`` for ``role_worker`` adapters."""
    if adapter.role in OPENAI_HTTP_ROLES:
        raise ConfigError(
            f"create_gateway() only supports RPC role_worker adapters; "
            f"role {adapter.role.value!r} runs as a native OpenAI HTTP server"
        )

    from ruainfer.gateways.am_actor import AMActorGateway
    from ruainfer.gateways.custom import CustomGateway
    from ruainfer.gateways.grounder import GrounderGateway
    from ruainfer.gateways.segmenter import SegmenterGateway

    mapping: dict[ModelRole, type[RoleGateway]] = {
        ModelRole.GROUNDER: GrounderGateway,
        ModelRole.SEGMENTER: SegmenterGateway,
        ModelRole.AM_ACTOR: AMActorGateway,
        ModelRole.CUSTOM: CustomGateway,
    }
    gateway_cls = mapping.get(adapter.role)
    if gateway_cls is None:
        raise ConfigError(f"no gateway registered for role {adapter.role.value!r}")
    return gateway_cls(adapter, **kwargs)
