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

"""Pure role-based Role-RPC gateways for RUAInfer role_worker endpoints."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ruainfer.gateways.am_actor import AMActorGateway
    from ruainfer.gateways.base import RoleGateway, create_gateway
    from ruainfer.gateways.custom import CustomGateway
    from ruainfer.gateways.grounder import GrounderGateway
    from ruainfer.gateways.segmenter import SegmenterGateway

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AMActorGateway": ("ruainfer.gateways.am_actor", "AMActorGateway"),
    "CustomGateway": ("ruainfer.gateways.custom", "CustomGateway"),
    "GrounderGateway": ("ruainfer.gateways.grounder", "GrounderGateway"),
    "RoleGateway": ("ruainfer.gateways.base", "RoleGateway"),
    "SegmenterGateway": ("ruainfer.gateways.segmenter", "SegmenterGateway"),
    "create_gateway": ("ruainfer.gateways.base", "create_gateway"),
}

__all__ = [
    "AMActorGateway",
    "CustomGateway",
    "GrounderGateway",
    "RoleGateway",
    "SegmenterGateway",
    "create_gateway",
]


def __getattr__(name: str) -> Any:
    """Resolve gateway exports lazily."""
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    from importlib import import_module

    module = import_module(module_name)
    return getattr(module, attr_name)
