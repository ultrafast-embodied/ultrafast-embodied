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

"""RUAInfer standalone embodied inference serving engine and client SDK."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ruainfer.client.discovery import RUAInferClient as RUAInferClient
    from ruainfer.client.discovery import connect as connect
    from ruainfer.config.plan import build_deployment_plan as build_deployment_plan
    from ruainfer.config.plan_models import DeploymentPlan as DeploymentPlan
    from ruainfer.config.schema import (
        EndpointConfig as EndpointConfig,
    )
    from ruainfer.config.schema import (
        RUAInferConfig as RUAInferConfig,
    )
    from ruainfer.core.config import ModelConfig as ModelConfig
    from ruainfer.core.manifest import (
        RoleEndpoint as RoleEndpoint,
    )
    from ruainfer.core.manifest import (
        StackManifest as StackManifest,
    )
    from ruainfer.core.roles import ModelRole as ModelRole

__version__ = "0.1.0"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DeploymentPlan": ("ruainfer.config.plan_models", "DeploymentPlan"),
    "EndpointConfig": ("ruainfer.config.schema", "EndpointConfig"),
    "IngressMediaPipeline": ("ruainfer.media.pipeline", "IngressMediaPipeline"),
    "ModelConfig": ("ruainfer.core.config", "ModelConfig"),
    "ModelRole": ("ruainfer.core.roles", "ModelRole"),
    "RUAInferClient": ("ruainfer.client.discovery", "RUAInferClient"),
    "RUAInferConfig": ("ruainfer.config.schema", "RUAInferConfig"),
    "RoleEndpoint": ("ruainfer.core.manifest", "RoleEndpoint"),
    "StackManifest": ("ruainfer.core.manifest", "StackManifest"),
    "build_deployment_plan": ("ruainfer.config.plan", "build_deployment_plan"),
    "connect": ("ruainfer.client.discovery", "connect"),
    "load_config": ("ruainfer.config.loader", "load_config"),
}

__all__ = ["__version__", *sorted(_LAZY_EXPORTS)]


def __getattr__(name: str) -> Any:
    """Resolve top-level exports lazily to keep startup lightweight."""
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    from importlib import import_module

    module = import_module(module_name)
    return getattr(module, attr_name)
