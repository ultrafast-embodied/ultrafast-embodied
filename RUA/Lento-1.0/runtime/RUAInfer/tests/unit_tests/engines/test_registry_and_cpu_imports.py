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

"""Pure-CPU import safety, engine registry, and loopback healthcheck tests."""

from __future__ import annotations

import importlib.util
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from ruainfer.core.config import ModelConfig
from ruainfer.core.errors import BackendNotInstalledError, ConfigError
from ruainfer.core.roles import ModelRole
from ruainfer.engines import (
    EngineBackend,
    EngineLaunchSpec,
    PyTorchEngineBackend,
    SGLangEngineBackend,
    Strata9EngineBackend,
    VllmEngineBackend,
    get_engine,
    list_engines,
    register_engine,
)
from ruainfer.engines.kernels import sm90_hopper, sm103_blackwell, sm120_rtx


def test_pure_cpu_lazy_imports() -> None:
    """Importing engine and kernel packages must not eagerly load GPU libraries."""
    assert hasattr(sm90_hopper, "__all__")
    assert hasattr(sm103_blackwell, "__all__")
    assert hasattr(sm120_rtx, "__all__")
    assert VllmEngineBackend.name == "vllm"
    assert SGLangEngineBackend.name == "sglang"
    assert PyTorchEngineBackend.name == "pytorch"
    assert Strata9EngineBackend.name == "strata9"
    if importlib.util.find_spec("vllm") is None:
        assert "vllm" not in sys.modules
    if importlib.util.find_spec("sglang") is None:
        assert "sglang" not in sys.modules


def test_builtin_engine_registry_and_custom_plugin() -> None:
    """Built-in engines are discoverable and custom engines register cleanly."""
    engines = list_engines()
    assert {"pytorch", "sglang", "strata9", "vllm"}.issubset(set(engines))
    assert isinstance(get_engine("vllm"), VllmEngineBackend)
    assert isinstance(get_engine("sglang"), SGLangEngineBackend)
    assert isinstance(get_engine("pytorch"), PyTorchEngineBackend)
    assert isinstance(get_engine("strata9"), Strata9EngineBackend)

    with pytest.raises(ConfigError):
        get_engine("nonexistent_engine")

    @register_engine("dummy_test_engine")
    class _DummyEngine(EngineBackend):
        name = "dummy_test_engine"

        def build_launch_spec(
            self,
            model: ModelConfig,
            hardware: Any = None,
            *,
            python_executable: str | None = None,
        ) -> EngineLaunchSpec:
            del hardware, python_executable
            return EngineLaunchSpec(
                engine=self.name,
                role=model.role,
                model_id=model.model_id,
                command=["echo", model.model_id],
            )

    assert "dummy_test_engine" in list_engines()
    inst = get_engine("dummy_test_engine")
    spec = inst.build_launch_spec(
        ModelConfig(role=ModelRole.CUSTOM, model_id="custom/dummy")
    )
    assert spec.command == ["echo", "custom/dummy"]


def test_sglang_missing_runtime_error_when_uninstalled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SGLangEngineBackend.require_runtime raises BackendNotInstalledError cleanly."""
    monkeypatch.setattr(
        SGLangEngineBackend, "is_available", classmethod(lambda cls: False)
    )
    with pytest.raises(BackendNotInstalledError, match="sglang"):
        SGLangEngineBackend.require_runtime()


def test_loopback_healthcheck() -> None:
    """EngineBackend.healthcheck succeeds on HTTP 200 /health and fails on errors."""
    status_box = [200]

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            del format, args

        def do_GET(self) -> None:
            self.send_response(status_box[0])
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        engine = get_engine("vllm")
        assert engine.healthcheck(f"http://127.0.0.1:{port}", timeout_s=1.0) is True
        status_box[0] = 503
        assert engine.healthcheck(f"http://127.0.0.1:{port}", timeout_s=1.0) is False
    finally:
        server.shutdown()
        server.server_close()
