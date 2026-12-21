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

"""Abstract base classes and launch specifications for inference engines."""

from __future__ import annotations

import http.client
import json
import socket
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from ruainfer.core.config import HardwareConfig, ModelConfig
from ruainfer.core.roles import ModelRole


@dataclass
class EngineLaunchSpec:
    """Resolved process command, environment, and endpoint metadata for an engine."""

    engine: str
    role: ModelRole
    model_id: str
    command: list[str]
    env: dict[str, str] = field(default_factory=dict)
    host: str = "127.0.0.1"
    port: int = 8000
    unix_socket: str | None = None
    healthcheck_url: str = ""
    supports_kv_eviction: bool = False
    capabilities: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.healthcheck_url:
            if self.unix_socket:
                self.healthcheck_url = f"unix://{self.unix_socket}/health"
            else:
                self.healthcheck_url = f"http://{self.host}:{self.port}/health"

    def to_dict(self) -> dict[str, Any]:
        """Serialize the launch specification to a plain dictionary."""
        data = asdict(self)
        data["role"] = self.role.value
        return data


def _apply_mps_env(
    env: dict[str, str],
    model: ModelConfig,
    hardware: HardwareConfig | None,
) -> None:
    """Apply CUDA MPS environment variables when enabled in hardware config."""
    if hardware is None or not hardware.mps.enabled:
        return
    env["CUDA_MPS_PIPE_DIRECTORY"] = hardware.mps.pipe_directory
    env["CUDA_MPS_LOG_DIRECTORY"] = hardware.mps.log_directory
    pct = model.mps_thread_percentage
    if pct is None:
        pct = hardware.mps.active_thread_percentage
    if pct is not None:
        env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(int(pct))


def build_role_worker_command(
    py_bin: str,
    model: ModelConfig,
    *,
    config_path: str | Path | None = None,
) -> list[str]:
    """Build a config-driven ``ruainfer.orchestrator.launcher --serve-role`` command."""
    cmd = [
        py_bin,
        "-m",
        "ruainfer.orchestrator.launcher",
        "--serve-role",
        model.role.value,
    ]
    if config_path is not None:
        cmd.extend(["--config", str(config_path)])
    else:
        cmd.extend(["--role-config", json.dumps(model.to_dict())])
    return cmd


class EngineBackend(ABC):
    """Abstract interface implemented by inference engine plugins."""

    name: ClassVar[str] = "base"
    supports_kv_eviction: ClassVar[bool] = False
    supports_speculative_decoding: ClassVar[bool] = False

    @classmethod
    def is_available(cls) -> bool:
        """Return whether the underlying engine runtime is installed."""
        return True

    def validate_config(
        self,
        model: ModelConfig,
        hardware: HardwareConfig | None = None,
    ) -> list[str]:
        """Validate model and hardware settings and return non-fatal warnings."""
        del model, hardware
        return []

    @abstractmethod
    def build_launch_spec(
        self,
        model: ModelConfig,
        hardware: HardwareConfig | None = None,
        *,
        python_executable: str | None = None,
        config_path: str | Path | None = None,
    ) -> EngineLaunchSpec:
        """Build the subprocess launch specification for a model role."""

    def healthcheck(
        self,
        endpoint_url: str,
        *,
        timeout_s: float = 2.0,
    ) -> bool:
        """Probe an engine's ``/health`` endpoint over HTTP or Unix domain socket."""
        if endpoint_url.startswith("unix://"):
            raw = endpoint_url[len("unix://") :]
            sock_path = raw.split("/health", 1)[0]
            try:
                conn = http.client.HTTPConnection("localhost", timeout=timeout_s)
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                sock.settimeout(timeout_s)
                sock.connect(sock_path)
                conn.sock = sock
                conn.request("GET", "/health")
                resp = conn.getresponse()
                resp.read()
                conn.close()
                return 200 <= resp.status < 300
            except OSError:
                return False

        target = endpoint_url.rstrip("/")
        if not target.endswith("/health"):
            target = f"{target}/health"
        req = urllib.request.Request(target, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return 200 <= int(resp.status) < 300
        except (urllib.error.URLError, OSError, ValueError):
            return False
