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

"""DeployKernels registry interface for in-tree Qwen3.8 Blackwell megakernels."""

from __future__ import annotations

import importlib
import os
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class DeployKernels(ABC):
    """A model family's vLLM classes and patches for a low-latency single-session server."""

    ENV = "RUAINFER_BLACKWELL_KERNELS"

    @classmethod
    def export(cls, path: str) -> type[DeployKernels]:
        """Export the deploy kernels class path to spawned vLLM worker processes."""
        os.environ[cls.ENV] = path
        return cls.from_env()

    @classmethod
    def from_env(cls) -> type[DeployKernels] | None:
        """Resolve the deploy kernels class named in the environment, or None."""
        path = os.environ.get(cls.ENV)
        if not path:
            return None
        module_path, _, class_name = path.rpartition(".")
        return getattr(importlib.import_module(module_path), class_name)

    @classmethod
    def is_enabled(cls) -> bool:
        """Whether the server enabled these deploy kernels."""
        return cls.from_env() is cls

    @classmethod
    @abstractmethod
    def configure_server(
        cls,
        compilation_config: dict,
        max_num_seqs: int,
        max_num_batched_tokens: int,
    ) -> None:
        """Configure server-side engine compilation settings before engine creation."""

    @classmethod
    @abstractmethod
    def install_worker(cls, vllm_config: VllmConfig) -> None:
        """Install deploy kernel classes and patches in a vLLM worker before model build."""
