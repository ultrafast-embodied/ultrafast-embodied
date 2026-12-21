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

"""Hopper (SM90a) CUDA kernels and vLLM worker extension for Qwen3.8-27B."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .cuda_extension import ensure_cuda_toolkit_on_env, load_hopper_ops
    from .worker_extension import HopperQwen38WorkerExtension

__all__ = [
    "HopperQwen38WorkerExtension",
    "ensure_cuda_toolkit_on_env",
    "load_hopper_ops",
]


def __getattr__(name: str) -> Any:
    if name in ("ensure_cuda_toolkit_on_env", "load_hopper_ops"):
        from . import cuda_extension

        return getattr(cuda_extension, name)
    if name == "HopperQwen38WorkerExtension":
        from .worker_extension import HopperQwen38WorkerExtension

        return HopperQwen38WorkerExtension
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
