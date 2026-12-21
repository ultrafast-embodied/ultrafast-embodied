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

"""Unit tests for ``ruainfer.utils`` logging and RPC exports."""

from __future__ import annotations

import ruainfer.utils
from ruainfer.utils import RpcClient, RpcServer, get_logger


def test_utils_exports_and_logger() -> None:
    logger = get_logger("rpc_test")
    assert logger.name == "ruainfer.rpc_test"
    assert RpcClient is ruainfer.utils.rpc.RpcClient
    assert RpcServer is ruainfer.utils.rpc.RpcServer
