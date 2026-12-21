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

"""Strict YAML and mapping loaders for RUAInfer v3 configuration."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from ruainfer.config.schema import RUAInferConfig
from ruainfer.core.errors import ConfigError


class ConfigValidationError(ConfigError, ValueError):
    """Raised when configuration parsing or strict Pydantic validation fails."""


def load_config_dict(data: Mapping[str, Any]) -> RUAInferConfig:
    """Validate an in-memory mapping into a strict ``RUAInferConfig``.

    Args:
        data: Configuration mapping loaded from YAML or constructed in Python.

    Returns:
        Validated ``RUAInferConfig`` instance.

    Raises:
        ConfigValidationError: If ``data`` is not a mapping or fails validation.
    """
    if not isinstance(data, Mapping):
        raise ConfigValidationError(
            f"RUAInfer configuration root must be a mapping, got {type(data).__name__}"
        )
    try:
        return RUAInferConfig.model_validate(dict(data))
    except ValidationError as exc:
        raise ConfigValidationError(f"invalid RUAInfer configuration:\n{exc}") from exc


def load_config_yaml(text: str) -> RUAInferConfig:
    """Parse YAML text into a strict ``RUAInferConfig``.

    Args:
        text: Raw YAML string.

    Returns:
        Validated ``RUAInferConfig`` instance.

    Raises:
        ConfigValidationError: If YAML syntax is invalid or validation fails.
    """
    try:
        parsed = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigValidationError(
            f"failed to parse YAML configuration: {exc}"
        ) from exc
    if parsed is None:
        raise ConfigValidationError("configuration YAML is empty")
    if not isinstance(parsed, Mapping):
        raise ConfigValidationError(
            f"configuration YAML root must be a mapping, got {type(parsed).__name__}"
        )
    return load_config_dict(parsed)


def load_config(path: str | Path) -> RUAInferConfig:
    """Load and strictly validate a RUAInfer v3 YAML configuration file.

    Args:
        path: Path to a YAML configuration file.

    Returns:
        Validated ``RUAInferConfig`` instance.

    Raises:
        ConfigValidationError: If the file cannot be read or fails validation.
    """
    cfg_path = Path(path).expanduser()
    if not cfg_path.is_file():
        raise ConfigValidationError(f"configuration file not found: {cfg_path}")
    try:
        text = cfg_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigValidationError(
            f"failed to read configuration file {cfg_path}: {exc}"
        ) from exc
    return load_config_yaml(text)
