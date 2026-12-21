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

"""Base interfaces, runtime probe, and errors for opt-in RUAInfer plugins."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from ruainfer.config.plan_models import EndpointLaunchSpec
from ruainfer.config.schema import EndpointConfig, PluginConfig
from ruainfer.core.errors import RUAInferError


class PluginError(RUAInferError):
    """Base exception for opt-in plugin failures."""


class PluginNotFoundError(PluginError, KeyError):
    """Raised when a configured plugin name is not registered."""


class PluginPreflightError(PluginError):
    """Raised when a plugin's config or runtime prerequisites are not satisfied."""


def _resolve_python_executable(python_exe: str | None) -> Path | None:
    if not python_exe:
        return None
    resolved_bin = shutil.which(python_exe)
    return Path(resolved_bin) if resolved_bin else Path(python_exe).expanduser()


def _is_same_python(candidate: Path) -> bool:
    try:
        return candidate.resolve() == Path(sys.executable).resolve()
    except OSError:
        return str(candidate) == sys.executable


def _parse_visible_gpu_ids(raw: str | None) -> list[int] | None:
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    if stripped.lower() in {"none", "nodevfiles", "-1"}:
        return []
    ids: list[int] = []
    for token in stripped.split(","):
        part = token.strip()
        if not part:
            continue
        try:
            ids.append(int(part))
        except ValueError:
            return None
    return ids


@dataclass
class RuntimeProbe:
    """Lazy environment probe for plugin preflight checks.

    Tests may pass explicit ``available_modules`` and ``gpu_capabilities`` to
    exercise preflight pass/failure behavior deterministically without GPUs.
    """

    available_modules: frozenset[str] | set[str] | None = None
    gpu_capabilities: list[tuple[int, int]] | None = None
    _module_cache: dict[tuple[str, str], bool] = field(
        default_factory=dict, init=False, repr=False
    )

    def is_python_available(self, python_exe: str | None) -> bool:
        """Return whether ``python_exe`` (when specified) exists and is executable."""
        if self.available_modules is not None or not python_exe:
            return True
        candidate = _resolve_python_executable(python_exe)
        return candidate is not None and candidate.is_file()

    def is_module_available(
        self,
        module_name: str,
        *,
        python_exe: str | None = None,
    ) -> bool:
        """Return whether ``module_name`` can be resolved in the target Python."""
        if self.available_modules is not None:
            return module_name in self.available_modules

        if python_exe:
            candidate = _resolve_python_executable(python_exe)
            if candidate is None or not candidate.is_file():
                return False
            if not _is_same_python(candidate):
                cache_key = (str(candidate), module_name)
                cached = self._module_cache.get(cache_key)
                if cached is not None:
                    return cached
                try:
                    proc = subprocess.run(
                        [
                            str(candidate),
                            "-c",
                            (
                                "import importlib.util, sys; "
                                "sys.exit(0 if importlib.util.find_spec(sys.argv[1]) "
                                "is not None else 1)"
                            ),
                            module_name,
                        ],
                        capture_output=True,
                        text=True,
                        timeout=10.0,
                    )
                    ok = proc.returncode == 0
                except Exception:
                    ok = False
                self._module_cache[cache_key] = ok
                return ok

        try:
            return importlib.util.find_spec(module_name) is not None
        except (ImportError, ModuleNotFoundError, ValueError):
            return False

    def get_gpu_capabilities(
        self,
        gpu_ids: list[int] | None = None,
        *,
        cuda_visible_devices: str | None = None,
    ) -> list[tuple[int, int]]:
        """Return CUDA ``(major, minor)`` compute capabilities for target GPUs."""
        visible_str = (
            cuda_visible_devices
            if cuda_visible_devices is not None
            else os.environ.get("CUDA_VISIBLE_DEVICES")
        )
        visible_ids = _parse_visible_gpu_ids(visible_str)

        if self.gpu_capabilities is not None:
            all_caps = list(self.gpu_capabilities)
            if visible_ids is not None:
                visible_caps = [
                    all_caps[i] for i in visible_ids if 0 <= i < len(all_caps)
                ]
            else:
                visible_caps = all_caps
            if not gpu_ids:
                return visible_caps
            selected: list[tuple[int, int]] = []
            for idx in gpu_ids:
                if 0 <= idx < len(visible_caps):
                    selected.append(visible_caps[idx])
                elif (
                    visible_ids is not None
                    and idx in visible_ids
                    and 0 <= idx < len(all_caps)
                ):
                    selected.append(all_caps[idx])
            return selected

        phys_caps = self._detect_system_gpu_capabilities()
        if not phys_caps:
            return []

        if visible_ids is not None:
            visible_caps = [phys_caps[i] for i in visible_ids if i in phys_caps]
        else:
            visible_caps = [phys_caps[k] for k in sorted(phys_caps)]

        if not gpu_ids:
            return visible_caps

        selected = []
        for idx in gpu_ids:
            if 0 <= idx < len(visible_caps):
                selected.append(visible_caps[idx])
            elif visible_ids is not None and idx in visible_ids and idx in phys_caps:
                selected.append(phys_caps[idx])
        return selected

    @staticmethod
    def _detect_system_gpu_capabilities() -> dict[int, tuple[int, int]]:
        """Detect physical/visible CUDA compute capabilities via nvidia-smi or torch."""
        smi = shutil.which("nvidia-smi")
        if smi:
            try:
                proc = subprocess.run(
                    [smi, "--query-gpu=index,compute_cap", "--format=csv,noheader"],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=2.0,
                )
                caps: dict[int, tuple[int, int]] = {}
                for line in proc.stdout.splitlines():
                    stripped = line.strip()
                    if not stripped or "," not in stripped:
                        continue
                    idx_s, cap_s = (part.strip() for part in stripped.split(",", 1))
                    if "." not in cap_s:
                        continue
                    major_s, minor_s = cap_s.split(".", 1)
                    try:
                        caps[int(idx_s)] = (int(major_s), int(minor_s))
                    except ValueError:
                        continue
                if caps:
                    return caps
            except Exception:
                pass

        if importlib.util.find_spec("torch") is not None:
            try:
                import torch

                if torch.cuda.is_available():
                    return {
                        i: tuple(int(x) for x in torch.cuda.get_device_capability(i))  # type: ignore[misc]
                        for i in range(torch.cuda.device_count())
                    }
            except Exception:
                pass
        return {}


class EndpointPlugin(ABC):
    """Abstract interface for opt-in endpoint optimization plugins."""

    name: ClassVar[str] = "base"
    description: ClassVar[str] = ""

    def supports_endpoint(self, endpoint: EndpointConfig) -> bool:
        """Return whether this plugin applies to ``endpoint``."""
        del endpoint
        return True

    @abstractmethod
    def preflight_check(
        self,
        endpoint: EndpointConfig,
        plugin_config: PluginConfig | None = None,
        *,
        probe: RuntimeProbe | None = None,
    ) -> None:
        """Verify config and runtime prerequisites, raising ``PluginPreflightError``."""

    @abstractmethod
    def apply(
        self,
        endpoint_spec: EndpointLaunchSpec,
        endpoint: EndpointConfig,
        plugin_config: PluginConfig | None = None,
    ) -> EndpointLaunchSpec:
        """Mutate ``endpoint_spec`` with plugin CLI flags, env vars, and hooks."""
