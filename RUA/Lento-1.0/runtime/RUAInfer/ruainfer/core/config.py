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

"""Typed configuration models and YAML loaders for RUAInfer."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ruainfer.core.errors import ConfigError
from ruainfer.core.roles import ModelRole, parse_role


@dataclass
class MpsConfig:
    """NVIDIA CUDA MPS settings for co-located GPU execution."""

    enabled: bool = False
    active_thread_percentage: int | None = None
    pipe_directory: str = "/tmp/nvidia-mps"
    log_directory: str = "/tmp/nvidia-mps-log"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> MpsConfig:
        """Construct MpsConfig from an optional mapping."""
        if not data:
            return cls()
        pct = data.get("active_thread_percentage")
        return cls(
            enabled=bool(data.get("enabled", False)),
            active_thread_percentage=int(pct) if pct is not None else None,
            pipe_directory=str(data.get("pipe_directory", "/tmp/nvidia-mps")),
            log_directory=str(data.get("log_directory", "/tmp/nvidia-mps-log")),
        )


@dataclass
class HardwareConfig:
    """Target GPU hardware configuration for a stack deployment."""

    profile: str = "auto"
    gpu_ids: list[int] = field(default_factory=list)
    max_gpus: int = 8
    precision: str = "bf16"
    mps: MpsConfig = field(default_factory=MpsConfig)
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> HardwareConfig:
        """Construct HardwareConfig from an optional mapping."""
        if not data:
            return cls()
        mps_raw = data.get("mps")
        mps = (
            mps_raw
            if isinstance(mps_raw, MpsConfig)
            else MpsConfig.from_dict(mps_raw if isinstance(mps_raw, Mapping) else None)
        )
        known = {"profile", "gpu_ids", "max_gpus", "precision", "mps", "extra"}
        extra = dict(data.get("extra", {}))
        for key, value in data.items():
            if key not in known:
                extra[key] = value
        return cls(
            profile=str(data.get("profile", "auto")),
            gpu_ids=[int(g) for g in data.get("gpu_ids", [])],
            max_gpus=int(data.get("max_gpus", 8)),
            precision=str(data.get("precision", "bf16")),
            mps=mps,
            extra=extra,
        )


@dataclass
class SpeculativeConfig:
    """Speculative decoding configuration for a model role."""

    enabled: bool = False
    method: str | None = None
    draft_model: str | None = None
    num_speculative_tokens: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> SpeculativeConfig:
        """Construct SpeculativeConfig from an optional mapping."""
        if not data:
            return cls()
        known = {"enabled", "method", "draft_model", "num_speculative_tokens", "extra"}
        extra = dict(data.get("extra", {}))
        for key, value in data.items():
            if key not in known:
                extra[key] = value
        method = data.get("method")
        draft = data.get("draft_model")
        return cls(
            enabled=bool(data.get("enabled", bool(method))),
            method=str(method) if method is not None else None,
            draft_model=str(draft) if draft is not None else None,
            num_speculative_tokens=int(data.get("num_speculative_tokens", 0)),
            extra=extra,
        )


@dataclass
class QuantizationConfig:
    """Quantization and KV/SSM cache precision settings."""

    method: str | None = None
    kv_cache_dtype: str = "auto"
    ssm_cache_dtype: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> QuantizationConfig:
        """Construct QuantizationConfig from an optional mapping."""
        if not data:
            return cls()
        known = {"method", "kv_cache_dtype", "ssm_cache_dtype", "extra"}
        extra = dict(data.get("extra", {}))
        for key, value in data.items():
            if key not in known:
                extra[key] = value
        method = data.get("method")
        ssm = data.get("ssm_cache_dtype")
        return cls(
            method=str(method) if method is not None else None,
            kv_cache_dtype=str(data.get("kv_cache_dtype", "auto")),
            ssm_cache_dtype=str(ssm) if ssm is not None else None,
            extra=extra,
        )


@dataclass
class ModelConfig:
    """Serving and engine configuration for a single model role."""

    role: ModelRole
    model_id: str
    adapter: str = ""
    engine: str = "vllm"
    host: str = "127.0.0.1"
    port: int = 8000
    unix_socket: str | None = None
    gpus: list[int] = field(default_factory=list)
    tensor_parallel_size: int = 1
    data_parallel_size: int = 1
    gpu_memory_utilization: float = 0.5
    max_model_len: int | None = None
    max_num_seqs: int = 16
    max_num_batched_tokens: int | None = None
    dtype: str = "bfloat16"
    enable_prefix_caching: bool = True
    enable_cuda_graph: bool = True
    mps_thread_percentage: int | None = None
    speculative: SpeculativeConfig = field(default_factory=SpeculativeConfig)
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    capabilities: list[str] = field(default_factory=list)
    engine_args: dict[str, Any] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.role = parse_role(self.role)
        if not self.model_id:
            raise ConfigError(
                f"ModelConfig for role {self.role.value!r} needs model_id"
            )

    @property
    def endpoint_url(self) -> str:
        """Return the base URL or Unix socket URI for this model service."""
        if self.unix_socket:
            return f"unix://{self.unix_socket}"
        return f"http://{self.host}:{self.port}"

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dictionary."""
        data = asdict(self)
        data["role"] = self.role.value
        return data

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any], *, default_role: str | None = None
    ) -> ModelConfig:
        """Construct a ModelConfig from a dictionary.

        Args:
            data: Mapping containing model configuration fields.
            default_role: Optional role name fallback if absent in mapping.

        Returns:
            Validated ModelConfig instance.

        Raises:
            ConfigError: If role or model_id is missing or invalid.
        """
        role_raw = data.get("role", default_role)
        if role_raw is None:
            raise ConfigError("ModelConfig requires 'role'")
        try:
            role = parse_role(role_raw)
        except ValueError as exc:
            raise ConfigError(f"invalid model role: {role_raw!r}") from exc
        model_id = data.get("model_id")
        if not isinstance(model_id, str) or not model_id:
            raise ConfigError(
                f"ModelConfig for role {role.value!r} requires 'model_id'"
            )
        spec_raw = data.get("speculative")
        speculative = (
            spec_raw
            if isinstance(spec_raw, SpeculativeConfig)
            else SpeculativeConfig.from_dict(
                spec_raw if isinstance(spec_raw, Mapping) else None
            )
        )
        quant_raw = data.get("quantization")
        quantization = (
            quant_raw
            if isinstance(quant_raw, QuantizationConfig)
            else QuantizationConfig.from_dict(
                quant_raw if isinstance(quant_raw, Mapping) else None
            )
        )
        max_model_len = data.get("max_model_len")
        max_batched = data.get("max_num_batched_tokens")
        mps_pct = data.get("mps_thread_percentage")
        unix_socket = data.get("unix_socket")
        return cls(
            role=role,
            model_id=model_id,
            adapter=str(data.get("adapter", "")),
            engine=str(data.get("engine", "vllm")),
            host=str(data.get("host", "127.0.0.1")),
            port=int(data.get("port", 8000)),
            unix_socket=str(unix_socket) if unix_socket else None,
            gpus=[int(g) for g in data.get("gpus", [])],
            tensor_parallel_size=int(data.get("tensor_parallel_size", 1)),
            data_parallel_size=int(data.get("data_parallel_size", 1)),
            gpu_memory_utilization=float(data.get("gpu_memory_utilization", 0.5)),
            max_model_len=int(max_model_len) if max_model_len is not None else None,
            max_num_seqs=int(data.get("max_num_seqs", 16)),
            max_num_batched_tokens=(
                int(max_batched) if max_batched is not None else None
            ),
            dtype=str(data.get("dtype", "bfloat16")),
            enable_prefix_caching=bool(data.get("enable_prefix_caching", True)),
            enable_cuda_graph=bool(data.get("enable_cuda_graph", True)),
            mps_thread_percentage=int(mps_pct) if mps_pct is not None else None,
            speculative=speculative,
            quantization=quantization,
            capabilities=[str(c) for c in data.get("capabilities", [])],
            engine_args=dict(data.get("engine_args", {})),
            env={str(k): str(v) for k, v in data.get("env", {}).items()},
        )


@dataclass
class StackConfig:
    """Multi-role stack configuration."""

    name: str = "lento"
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    models: dict[str, ModelConfig] = field(default_factory=dict)
    gateway_host: str = "127.0.0.1"
    gateway_port: int = 8080
    extra: dict[str, Any] = field(default_factory=dict)
    source_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the stack config to a dictionary."""
        return {
            "name": self.name,
            "hardware": asdict(self.hardware),
            "models": {role: model.to_dict() for role, model in self.models.items()},
            "gateway_host": self.gateway_host,
            "gateway_port": self.gateway_port,
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StackConfig:
        """Construct a StackConfig from a mapping.

        Args:
            data: Stack configuration mapping.

        Returns:
            Validated StackConfig instance.

        Raises:
            ConfigError: If the mapping structure is invalid.
        """
        if not isinstance(data, Mapping):
            raise ConfigError("StackConfig data must be a mapping")
        hw_raw = data.get("hardware")
        hardware = (
            hw_raw
            if isinstance(hw_raw, HardwareConfig)
            else HardwareConfig.from_dict(
                hw_raw if isinstance(hw_raw, Mapping) else None
            )
        )
        models_raw = data.get("models", data.get("roles", {}))
        if not isinstance(models_raw, Mapping):
            raise ConfigError("StackConfig 'models' must be a mapping")
        models: dict[str, ModelConfig] = {}
        for role_name, model_data in models_raw.items():
            if isinstance(model_data, ModelConfig):
                models[model_data.role.value] = model_data
            elif isinstance(model_data, Mapping):
                cfg = ModelConfig.from_dict(model_data, default_role=str(role_name))
                models[cfg.role.value] = cfg
            else:
                raise ConfigError(f"model entry for {role_name!r} must be a mapping")
        gateway_raw = data.get("gateway", {})
        gateway_host = data.get(
            "gateway_host",
            gateway_raw.get("host", "127.0.0.1")
            if isinstance(gateway_raw, Mapping)
            else "127.0.0.1",
        )
        gateway_port = data.get(
            "gateway_port",
            gateway_raw.get("port", 8080) if isinstance(gateway_raw, Mapping) else 8080,
        )
        return cls(
            name=str(data.get("name", data.get("stack", "lento"))),
            hardware=hardware,
            models=models,
            gateway_host=str(gateway_host),
            gateway_port=int(gateway_port),
            extra=dict(data.get("extra", {})),
        )


@dataclass
class RUAInferConfig:
    """Top-level RUAInfer configuration wrapper."""

    stack: StackConfig = field(default_factory=StackConfig)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dictionary."""
        return self.stack.to_dict()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RUAInferConfig:
        """Construct RUAInferConfig from a mapping."""
        if "stack" in data and isinstance(data["stack"], Mapping):
            return cls(stack=StackConfig.from_dict(data["stack"]))
        return cls(stack=StackConfig.from_dict(data))

    @classmethod
    def from_yaml(cls, path: str | Path) -> RUAInferConfig:
        """Load RUAInferConfig from a YAML file."""
        cfg = cls.from_dict(load_yaml(path))
        cfg.stack.source_path = str(Path(path).resolve())
        return cfg


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping from disk.

    Args:
        path: Path to YAML file.

    Returns:
        Parsed dictionary.

    Raises:
        ConfigError: If the file cannot be read or does not parse as a mapping.
    """
    yaml_path = Path(path)
    try:
        raw_text = yaml_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"failed to read config {yaml_path}: {exc}") from exc
    try:
        loaded = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {yaml_path}: {exc}") from exc
    if loaded is None:
        return {}
    if not isinstance(loaded, Mapping):
        raise ConfigError(f"expected YAML mapping at root of {yaml_path}")
    return dict(loaded)


def load_stack_config(path: str | Path) -> StackConfig:
    """Load a StackConfig from a YAML file.

    Args:
        path: Path to stack YAML file.

    Returns:
        Validated StackConfig.
    """
    return RUAInferConfig.from_yaml(path).stack
