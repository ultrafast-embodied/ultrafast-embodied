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

"""Base interface for RUAInfer model adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

from ruainfer.core.config import ModelConfig
from ruainfer.core.errors import ConfigError
from ruainfer.core.roles import ModelRole


class ModelAdapter(ABC):
    """Abstract base class for role-bound model adapters.

    Subclasses wrap a concrete model family (e.g. Qwen VLM, Molmo2, FastSAM+SigLIP2,
    SAM3) while exposing purely role-based methods to RUAInfer gateways. Heavy GPU
    libraries must be imported lazily inside ``load()`` or runtime helpers so CPU-only
    validation and unit tests remain dependency-light.
    """

    adapter_name: ClassVar[str] = "base"
    supported_roles: ClassVar[frozenset[ModelRole]] = frozenset()
    default_capabilities: ClassVar[tuple[str, ...]] = ()

    def __init__(self, config: ModelConfig) -> None:
        if self.supported_roles and config.role not in self.supported_roles:
            allowed = ", ".join(sorted(r.value for r in self.supported_roles))
            raise ConfigError(
                f"adapter {self.adapter_name!r} does not support role "
                f"{config.role.value!r} (expected one of: {allowed})"
            )
        self._config = config
        self._loaded = False

    @property
    def config(self) -> ModelConfig:
        """Return the ModelConfig bound to this adapter."""
        return self._config

    @property
    def role(self) -> ModelRole:
        """Return the logical role served by this adapter."""
        return self._config.role

    @property
    def model_id(self) -> str:
        """Return the configured model identifier or checkpoint path."""
        return self._config.model_id

    @property
    def capabilities(self) -> tuple[str, ...]:
        """Return declared capabilities for manifest publication."""
        if self._config.capabilities:
            return tuple(self._config.capabilities)
        return self.default_capabilities

    @property
    def is_loaded(self) -> bool:
        """Whether backing weights or runtime handles have been initialized."""
        return self._loaded

    @abstractmethod
    def load(self) -> None:
        """Initialize the underlying model runtime."""

    def describe(self) -> dict[str, Any]:
        """Return structured metadata describing this adapter and its capabilities."""
        return {
            "adapter": self.adapter_name,
            "role": self.role.value,
            "model_id": self.model_id,
            "engine": self._config.engine,
            "capabilities": list(self.capabilities),
            "loaded": self._loaded,
        }

    def health(self) -> dict[str, Any]:
        """Return readiness status for gateway health checks."""
        return {
            "ok": True,
            "role": self.role.value,
            "adapter": self.adapter_name,
            "model_id": self.model_id,
            "loaded": self._loaded,
        }

    def close(self) -> None:
        """Release runtime resources held by this adapter."""
        self._loaded = False
