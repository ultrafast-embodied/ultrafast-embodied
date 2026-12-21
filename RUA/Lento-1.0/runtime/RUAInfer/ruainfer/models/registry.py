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

"""Plugin registry for RUAInfer model adapters."""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module

from ruainfer.core.config import ModelConfig
from ruainfer.core.errors import ConfigError
from ruainfer.core.roles import ModelRole
from ruainfer.models.base import ModelAdapter

_ADAPTER_REGISTRY: dict[str, type[ModelAdapter]] = {}

_BUILTIN_ADAPTERS: dict[str, tuple[str, str]] = {
    "qwen_vlm": ("ruainfer.models.qwen_vlm", "QwenVLMAdapter"),
    "molmo": ("ruainfer.models.molmo", "MolmoAdapter"),
    "fast_perception": ("ruainfer.models.fast_perception", "FastPerceptionAdapter"),
    "sam3": ("ruainfer.models.sam3", "Sam3Adapter"),
}

_DEFAULT_ROLE_ADAPTERS: dict[ModelRole, str] = {
    ModelRole.PLANNER: "qwen_vlm",
    ModelRole.OBSERVER: "qwen_vlm",
    ModelRole.GROUNDER: "molmo",
    ModelRole.SEGMENTER: "fast_perception",
}


def register_adapter(
    name: str,
) -> Callable[[type[ModelAdapter]], type[ModelAdapter]]:
    """Register a ModelAdapter subclass under a canonical adapter name."""
    key = name.strip().lower()
    if not key:
        raise ValueError("adapter name must be non-empty")

    def _decorator(cls: type[ModelAdapter]) -> type[ModelAdapter]:
        if not issubclass(cls, ModelAdapter):
            raise TypeError(f"{cls!r} must subclass ModelAdapter")
        _ADAPTER_REGISTRY[key] = cls
        return cls

    return _decorator


def _ensure_builtin(name: str) -> None:
    if name in _ADAPTER_REGISTRY:
        return
    target = _BUILTIN_ADAPTERS.get(name)
    if target is None:
        return
    module_name, attr_name = target
    module = import_module(module_name)
    cls = getattr(module, attr_name)
    if name not in _ADAPTER_REGISTRY:
        _ADAPTER_REGISTRY[name] = cls


def get_adapter(name: str) -> type[ModelAdapter]:
    """Return the registered ModelAdapter class for ``name``."""
    key = name.strip().lower()
    _ensure_builtin(key)
    cls = _ADAPTER_REGISTRY.get(key)
    if cls is None:
        available = ", ".join(list_adapters())
        raise ConfigError(f"unknown model adapter {name!r} (available: {available})")
    return cls


def list_adapters() -> list[str]:
    """Return all registered and built-in adapter names."""
    return sorted(set(_ADAPTER_REGISTRY) | set(_BUILTIN_ADAPTERS))


def resolve_adapter_name(config: ModelConfig) -> str:
    """Resolve the adapter key from ``config.adapter``, ``model_id``, or ``role``."""
    if config.adapter:
        return config.adapter.strip().lower()
    model_lower = config.model_id.lower()
    if config.role == ModelRole.SEGMENTER and "sam3" in model_lower:
        return "sam3"
    if config.role == ModelRole.GROUNDER and "molmo" in model_lower:
        return "molmo"
    default = _DEFAULT_ROLE_ADAPTERS.get(config.role)
    if default is None:
        raise ConfigError(
            f"cannot infer default adapter for role {config.role.value!r}; "
            "set ModelConfig.adapter explicitly"
        )
    return default


def create_adapter(config: ModelConfig) -> ModelAdapter:
    """Instantiate the ModelAdapter matching ``config``."""
    adapter_name = resolve_adapter_name(config)
    adapter_cls = get_adapter(adapter_name)
    return adapter_cls(config)
