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

"""Direct PyTorch engine backend for SAM3, FastSAM, AM-actor, and custom roles."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import ClassVar

from ruainfer.core.config import HardwareConfig, ModelConfig
from ruainfer.core.errors import BackendNotInstalledError, ConfigError
from ruainfer.engines.base import (
    EngineBackend,
    EngineLaunchSpec,
    _apply_mps_env,
    build_role_worker_command,
)
from ruainfer.engines.registry import register_engine


@register_engine("pytorch")
class PyTorchEngineBackend(EngineBackend):
    """Direct PyTorch serving backend without vLLM/SGLang dependency."""

    name: ClassVar[str] = "pytorch"
    supports_kv_eviction: ClassVar[bool] = False
    supports_speculative_decoding: ClassVar[bool] = False

    @classmethod
    def is_available(cls) -> bool:
        """Return whether ``torch`` is installed in the current environment."""
        return importlib.util.find_spec("torch") is not None

    @classmethod
    def require_runtime(cls) -> None:
        """Raise ``BackendNotInstalledError`` when PyTorch is unavailable."""
        if not cls.is_available():
            raise BackendNotInstalledError(
                "PyTorch ('torch') is not installed in the active environment."
            )

    def validate_config(
        self,
        model: ModelConfig,
        hardware: HardwareConfig | None = None,
    ) -> list[str]:
        """Validate ``ModelConfig`` for direct PyTorch role serving."""
        warnings: list[str] = []
        if hardware is not None and hardware.max_gpus == 1 and len(model.gpus) > 1:
            raise ConfigError(
                f"hardware profile {hardware.profile!r} limits max_gpus=1, "
                f"got gpus={model.gpus}"
            )
        if not self.is_available():
            warnings.append(
                "torch is not installed locally; launch command generated for "
                "target GPU environment"
            )
        return warnings

    def build_launch_spec(
        self,
        model: ModelConfig,
        hardware: HardwareConfig | None = None,
        *,
        python_executable: str | None = None,
        config_path: str | Path | None = None,
    ) -> EngineLaunchSpec:
        """Build a direct PyTorch Role-RPC launch specification."""
        warnings = self.validate_config(model, hardware)
        py_bin = python_executable or sys.executable

        env: dict[str, str] = {"OMP_NUM_THREADS": "1"}
        if model.gpus:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in model.gpus)
        _apply_mps_env(env, model, hardware)
        for key, val in model.env.items():
            env[str(key)] = str(val)

        cmd = build_role_worker_command(py_bin, model, config_path=config_path)

        return EngineLaunchSpec(
            engine=self.name,
            role=model.role,
            model_id=model.model_id,
            command=cmd,
            env=env,
            host=model.host,
            port=model.port,
            unix_socket=model.unix_socket,
            supports_kv_eviction=self.supports_kv_eviction,
            capabilities=list(model.capabilities),
            warnings=warnings,
            metadata={"runtime_installed": self.is_available()},
        )
