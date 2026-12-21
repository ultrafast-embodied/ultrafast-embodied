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

"""Exception hierarchy for RUAInfer."""

from __future__ import annotations


class RUAInferError(Exception):
    """Base exception for all RUAInfer errors."""


class ConfigError(RUAInferError):
    """Raised when configuration files or values are invalid."""


class ManifestError(RUAInferError):
    """Raised when a StackManifest cannot be parsed or validated."""


class RoleNotFoundError(RUAInferError):
    """Raised when a requested model role is missing from a manifest or stack."""

    def __init__(self, role: str, message: str | None = None) -> None:
        self.role = role
        super().__init__(message or f"role {role!r} is not configured")


class ProtocolError(RUAInferError):
    """Base exception for wire protocol and serialization failures."""


class CodecError(ProtocolError):
    """Raised when encoding or decoding wire payloads fails."""


class RpcError(ProtocolError):
    """Raised when an RPC call fails on transport or server execution."""

    def __init__(
        self,
        method: str,
        message: str,
        *,
        code: str = "rpc_error",
        status_code: int | None = None,
    ) -> None:
        self.method = method
        self.code = code
        self.status_code = status_code
        super().__init__(f"{method} [{code}]: {message}")


class HardwareError(RUAInferError):
    """Raised when GPU detection or hardware validation fails."""


class BackendNotInstalledError(RUAInferError):
    """Raised when an optional inference engine runtime is not installed."""
