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

"""Generic single-GPU / co-located NVIDIA CUDA MPS lifecycle manager."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ruainfer.config.plan_models import MpsPlan
from ruainfer.config.schema import MpsConfig


class CudaMpsManager:
    """Manage an isolated ``nvidia-cuda-mps-control`` daemon for co-located endpoints."""

    def __init__(
        self,
        config: MpsConfig | None = None,
        *,
        cuda_visible_devices: str | int = "0",
    ) -> None:
        self.config = config or MpsConfig(enabled=False)
        self.cuda_visible_devices = str(cuda_visible_devices)
        self.pipe_dir = Path(self.config.pipe_directory)
        self.log_dir = Path(self.config.log_directory)
        self._running = False

    @classmethod
    def from_plan(
        cls,
        mps_plan: MpsPlan | None,
        *,
        cuda_visible_devices: str = "0",
    ) -> CudaMpsManager:
        """Construct a manager from a v3 ``MpsPlan`` (or disabled when ``None``)."""
        if mps_plan is None or not mps_plan.enabled:
            return cls(
                MpsConfig(enabled=False), cuda_visible_devices=cuda_visible_devices
            )
        return cls(
            MpsConfig(
                enabled=True,
                pipe_directory=mps_plan.pipe_directory,
                log_directory=mps_plan.log_directory,
            ),
            cuda_visible_devices=cuda_visible_devices,
        )

    @property
    def is_running(self) -> bool:
        """Whether this manager currently owns an active MPS daemon."""
        return self._running

    @staticmethod
    def is_available() -> bool:
        """Return whether ``nvidia-cuda-mps-control`` is on ``PATH``."""
        return shutil.which("nvidia-cuda-mps-control") is not None

    def base_env(self, base_env: Mapping[str, str] | None = None) -> dict[str, str]:
        """Build environment variables pointing to this manager's MPS directories."""
        env = dict(os.environ if base_env is None else base_env)
        env["CUDA_VISIBLE_DEVICES"] = self.cuda_visible_devices
        env["CUDA_MPS_PIPE_DIRECTORY"] = str(self.pipe_dir)
        env["CUDA_MPS_LOG_DIRECTORY"] = str(self.log_dir)
        return env

    @staticmethod
    def build_start_command() -> list[str]:
        """Return the command used to start the CUDA MPS control daemon."""
        return ["nvidia-cuda-mps-control", "-d"]

    @staticmethod
    def build_stop_command() -> list[str]:
        """Return the command used to stop the CUDA MPS control daemon."""
        return ["nvidia-cuda-mps-control"]

    def env_for_role(
        self,
        *,
        active_thread_percentage: int | None = None,
        base_env: Mapping[str, str] | None = None,
        cuda_visible_devices: str | None = None,
    ) -> dict[str, str]:
        """Build child-process environment for a co-located endpoint under MPS.

        Args:
            active_thread_percentage: Optional per-endpoint SM quota (1-100).
            base_env: Optional base environment mapping.
            cuda_visible_devices: Optional ``CUDA_VISIBLE_DEVICES`` override.

        Returns:
            Environment dict ready for ``subprocess.Popen``.

        Raises:
            ValueError: If ``active_thread_percentage`` is outside ``1..100``.
        """
        env = self.base_env(base_env)
        if cuda_visible_devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)
        if not self.config.enabled:
            for key in (
                "CUDA_MPS_PIPE_DIRECTORY",
                "CUDA_MPS_LOG_DIRECTORY",
                "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE",
            ):
                env.pop(key, None)
            return env
        pct = (
            active_thread_percentage
            if active_thread_percentage is not None
            else self.config.active_thread_percentage
        )
        if pct is not None:
            pct_int = int(pct)
            if not 1 <= pct_int <= 100:
                raise ValueError(
                    f"CUDA_MPS_ACTIVE_THREAD_PERCENTAGE must be in 1..100, got {pct_int}"
                )
            env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(pct_int)
        else:
            env.pop("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", None)
        return env

    def start(self, *, dry_run: bool = False) -> dict[str, Any]:
        """Start the CUDA MPS daemon if enabled (or return the launch plan on dry-run)."""
        if not self.config.enabled:
            return {"enabled": False, "started": False, "command": []}
        cmd = self.build_start_command()
        env = self.base_env()
        if dry_run:
            return {
                "enabled": True,
                "started": False,
                "dry_run": True,
                "command": cmd,
                "pipe_directory": str(self.pipe_dir),
                "log_directory": str(self.log_dir),
            }
        self.stop()
        self.pipe_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            cmd,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15.0,
            check=True,
        )
        time.sleep(0.2)
        self._running = True
        return {
            "enabled": True,
            "started": True,
            "command": cmd,
            "pipe_directory": str(self.pipe_dir),
            "log_directory": str(self.log_dir),
        }

    def stop(self) -> None:
        """Stop the managed CUDA MPS daemon cleanly if running."""
        if not self._running and not self.pipe_dir.exists():
            return
        try:
            subprocess.run(
                self.build_stop_command(),
                input="quit\n",
                text=True,
                env=self.base_env(),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15.0,
                check=False,
            )
        except Exception:
            pass
        time.sleep(0.2)
        shutil.rmtree(self.pipe_dir, ignore_errors=True)
        self._running = False

    def __enter__(self) -> CudaMpsManager:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()


CudaMpsController = CudaMpsManager
