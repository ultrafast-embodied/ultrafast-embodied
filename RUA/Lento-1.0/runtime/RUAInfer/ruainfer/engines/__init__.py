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

"""Pluggable inference engine backends and hardware kernel packages."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .base import EngineBackend, EngineLaunchSpec
    from .pytorch.backend import PyTorchEngineBackend
    from .registry import get_engine, get_engine_cls, list_engines, register_engine
    from .sglang.backend import SGLangEngineBackend
    from .strata9.backend import Strata9EngineBackend
    from .vllm.backend import VllmEngineBackend

__all__ = [
    "EngineBackend",
    "EngineLaunchSpec",
    "PyTorchEngineBackend",
    "SGLangEngineBackend",
    "Strata9EngineBackend",
    "VllmEngineBackend",
    "get_engine",
    "get_engine_cls",
    "list_engines",
    "register_engine",
]


def __getattr__(name: str) -> Any:
    if name in ("EngineBackend", "EngineLaunchSpec"):
        from . import base

        return getattr(base, name)
    if name in ("get_engine", "get_engine_cls", "list_engines", "register_engine"):
        from . import registry

        return getattr(registry, name)
    if name == "VllmEngineBackend":
        from .vllm.backend import VllmEngineBackend

        return VllmEngineBackend
    if name == "SGLangEngineBackend":
        from .sglang.backend import SGLangEngineBackend

        return SGLangEngineBackend
    if name == "PyTorchEngineBackend":
        from .pytorch.backend import PyTorchEngineBackend

        return PyTorchEngineBackend
    if name == "Strata9EngineBackend":
        from .strata9.backend import Strata9EngineBackend

        return Strata9EngineBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
