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

"""Standalone zero-GPU Python client SDK for RUAInfer v3."""

from ruainfer.client.discovery import (
    EndpointCatalog,
    OpenAIEndpointHandle,
    RUAInferClient,
    connect,
    fetch_manifest,
)
from ruainfer.client.roles import (
    AMActorClient,
    CustomRoleClient,
    GrounderClient,
    SegmenterClient,
)

__all__ = [
    "AMActorClient",
    "CustomRoleClient",
    "EndpointCatalog",
    "GrounderClient",
    "OpenAIEndpointHandle",
    "RUAInferClient",
    "SegmenterClient",
    "connect",
    "fetch_manifest",
]
