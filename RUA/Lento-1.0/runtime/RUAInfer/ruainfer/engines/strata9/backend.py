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

"""Pluggable Strata9 edge-side inference backend slot."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import ClassVar

from ruainfer.core.config import HardwareConfig, ModelConfig
from ruainfer.core.errors import BackendNotInstalledError, ConfigError
from ruainfer.engines.base import EngineBackend, EngineLaunchSpec, _apply_mps_env
from ruainfer.engines.registry import register_engine


@register_engine("strata9")
class Strata9EngineBackend(EngineBackend):
    """Pluggable Strata9 runtime slot for on-device / edge deployments."""

    name: ClassVar[str] = "strata9"
    supports_kv_eviction: ClassVar[bool] = False
    supports_speculative_decoding: ClassVar[bool] = False

    @classmethod
    def is_available(cls) -> bool:
        """Return whether ``strata9`` is installed in the current Python runtime."""
        return importlib.util.find_spec("strata9") is not None

    @classmethod
    def require_runtime(cls) -> None:
        """Raise ``BackendNotInstalledError`` with actionable install instructions."""
        if not cls.is_available():
            raise BackendNotInstalledError(
                "Strata9 edge runtime ('strata9') is not installed. Install your "
                "edge runtime package into the worker environment or switch the "
                "model config to `engine: vllm` or `engine: pytorch`."
            )

    def validate_config(
        self,
        model: ModelConfig,
        hardware: HardwareConfig | None = None,
    ) -> list[str]:
        """Validate ``ModelConfig`` for Strata9 edge serving."""
        warnings: list[str] = []
        if (
            hardware is not None
            and hardware.max_gpus == 1
            and (len(model.gpus) > 1 or model.tensor_parallel_size > 1)
        ):
            raise ConfigError(
                f"hardware profile {hardware.profile!r} limits max_gpus=1, "
                f"got gpus={model.gpus}, tp={model.tensor_parallel_size}"
            )
        if not self.is_available():
            warnings.append(
                "strata9 runtime is not installed locally; launch command "
                "generated for target edge Strata9 environment"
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
        """Build a Strata9 edge serving launch specification."""
        del config_path
        warnings = self.validate_config(model, hardware)
        py_bin = python_executable or sys.executable
        args = model.engine_args

        env: dict[str, str] = {"OMP_NUM_THREADS": "1"}
        if model.gpus:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in model.gpus)
        _apply_mps_env(env, model, hardware)
        for key, val in model.env.items():
            env[str(key)] = str(val)

        cmd: list[str] = [
            py_bin,
            "-m",
            "strata9.serve",
            "--role",
            model.role.value,
            "--model",
            model.model_id,
            "--host",
            model.host,
            "--port",
            str(model.port),
            "--dtype",
            model.dtype,
        ]
        if model.unix_socket:
            cmd.extend(["--unix-socket", model.unix_socket])
        if model.max_model_len is not None:
            cmd.extend(["--max-model-len", str(model.max_model_len)])
        if model.quantization.method:
            cmd.extend(["--quantization", model.quantization.method])
        if args.get("device"):
            cmd.extend(["--device", str(args["device"])])
        if args.get("num_threads") is not None:
            cmd.extend(["--num-threads", str(args["num_threads"])])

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
            metadata={"runtime_installed": self.is_available(), "tier": "edge"},
        )
