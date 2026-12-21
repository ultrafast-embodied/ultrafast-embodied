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

"""Model adapters implementing role-based embodied inference primitives."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ruainfer.models.base import ModelAdapter
    from ruainfer.models.fast_perception import FastPerceptionAdapter
    from ruainfer.models.molmo import MolmoAdapter
    from ruainfer.models.qwen_vlm import QwenVLMAdapter
    from ruainfer.models.registry import (
        create_adapter,
        get_adapter,
        list_adapters,
        register_adapter,
    )
    from ruainfer.models.sam3 import Sam3Adapter

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "FastPerceptionAdapter": (
        "ruainfer.models.fast_perception",
        "FastPerceptionAdapter",
    ),
    "ModelAdapter": ("ruainfer.models.base", "ModelAdapter"),
    "MolmoAdapter": ("ruainfer.models.molmo", "MolmoAdapter"),
    "QwenVLMAdapter": ("ruainfer.models.qwen_vlm", "QwenVLMAdapter"),
    "Sam3Adapter": ("ruainfer.models.sam3", "Sam3Adapter"),
    "create_adapter": ("ruainfer.models.registry", "create_adapter"),
    "get_adapter": ("ruainfer.models.registry", "get_adapter"),
    "list_adapters": ("ruainfer.models.registry", "list_adapters"),
    "register_adapter": ("ruainfer.models.registry", "register_adapter"),
}

__all__ = [
    "FastPerceptionAdapter",
    "ModelAdapter",
    "MolmoAdapter",
    "QwenVLMAdapter",
    "Sam3Adapter",
    "create_adapter",
    "get_adapter",
    "list_adapters",
    "register_adapter",
]


def __getattr__(name: str) -> Any:
    """Resolve model adapter exports lazily to keep CPU imports lightweight."""
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    from importlib import import_module

    module = import_module(module_name)
    return getattr(module, attr_name)
