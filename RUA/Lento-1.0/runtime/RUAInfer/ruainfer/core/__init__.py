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

"""Core roles, model/manifest schemas, and exception primitives."""

from ruainfer.core.config import (
    ModelConfig,
    MpsConfig,
    QuantizationConfig,
    SpeculativeConfig,
    load_yaml,
)
from ruainfer.core.errors import (
    BackendNotInstalledError,
    CodecError,
    ConfigError,
    HardwareError,
    ManifestError,
    ProtocolError,
    RoleNotFoundError,
    RpcError,
    RUAInferError,
)
from ruainfer.core.manifest import (
    MANIFEST_PATH,
    PROTOCOL_VERSION,
    RoleEndpoint,
    StackManifest,
)
from ruainfer.core.roles import (
    BUILTIN_ROLES,
    OPENAI_HTTP_ROLES,
    RESERVED_ROLES,
    ROLE_RPC_ROLES,
    ModelRole,
    RoleProtocol,
    default_protocol_for_role,
    normalize_role_name,
    parse_role,
    split_role_name,
)

__all__ = [
    "BUILTIN_ROLES",
    "BackendNotInstalledError",
    "CodecError",
    "ConfigError",
    "HardwareError",
    "MANIFEST_PATH",
    "ManifestError",
    "ModelConfig",
    "ModelRole",
    "MpsConfig",
    "OPENAI_HTTP_ROLES",
    "PROTOCOL_VERSION",
    "ProtocolError",
    "QuantizationConfig",
    "RESERVED_ROLES",
    "ROLE_RPC_ROLES",
    "RUAInferError",
    "RoleEndpoint",
    "RoleNotFoundError",
    "RoleProtocol",
    "RpcError",
    "SpeculativeConfig",
    "StackManifest",
    "default_protocol_for_role",
    "load_yaml",
    "normalize_role_name",
    "parse_role",
    "split_role_name",
]
