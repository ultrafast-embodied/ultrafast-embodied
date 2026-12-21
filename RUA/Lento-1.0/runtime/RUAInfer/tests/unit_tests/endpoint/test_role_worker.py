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

"""Unit tests for ``ruainfer.endpoint.role_worker`` CLI and config translation."""

from __future__ import annotations

from pathlib import Path

import pytest

from ruainfer.config import build_deployment_plan, load_config
from ruainfer.core.errors import ConfigError
from ruainfer.core.roles import ModelRole
from ruainfer.endpoint.role_worker import build_parser, resolve_endpoint_model_config

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_role_worker_resolves_lento_preset_argv() -> None:
    """role_worker argv emitted by build_deployment_plan parses cleanly."""
    cfg_path = REPO_ROOT / "configs" / "lento" / "b300_1gpu.yaml"
    cfg = load_config(cfg_path)
    plan = build_deployment_plan(cfg, config_path=cfg_path)
    parser = build_parser()

    for ep_name in ("molmo", "fastseg"):
        ep_spec = plan.endpoints[ep_name]
        assert ep_spec.argv[1:3] == ["-m", "ruainfer.endpoint.role_worker"]
        parsed, unknown = parser.parse_known_args(ep_spec.argv[3:])
        assert unknown == []
        model_cfg = resolve_endpoint_model_config(parsed)
        assert model_cfg.port == ep_spec.port
        assert model_cfg.adapter == ep_spec.adapter
        if ep_name == "molmo":
            assert model_cfg.role is ModelRole.GROUNDER
            assert model_cfg.speculative.method == "point_ngram"
            assert model_cfg.engine_args["max_crops"] == 6
        else:
            assert model_cfg.role is ModelRole.SEGMENTER
            assert model_cfg.engine == "pytorch"
            assert "detector_checkpoint" in model_cfg.engine_args


def test_role_worker_inline_flags_fallback() -> None:
    """role_worker also resolves direct CLI flags when --config is omitted."""
    parser = build_parser()
    parsed, _ = parser.parse_known_args(
        [
            "--endpoint",
            "sam3",
            "--api",
            "segmenter",
            "--adapter",
            "sam3",
            "--runtime",
            "torch",
            "--model",
            "facebook/sam3",
            "--port",
            "29325",
        ]
    )
    model_cfg = resolve_endpoint_model_config(parsed)
    assert model_cfg.role is ModelRole.SEGMENTER
    assert model_cfg.adapter == "sam3"
    assert model_cfg.engine == "pytorch"
    assert model_cfg.port == 29325

    bad_parsed, _ = parser.parse_known_args(["--endpoint", "missing"])
    with pytest.raises(ConfigError, match="requires --config"):
        resolve_endpoint_model_config(bad_parsed)


def test_molmo_point_ngram_env_activation(monkeypatch: pytest.MonkeyPatch) -> None:
    """RUAINFER_MOLMO_POINT_NGRAM=1 enables point_ngram + MolmoSpecWorkerExtension without YAML speculative."""
    import sys
    import types

    from ruainfer.config.schema import EndpointConfig
    from ruainfer.endpoint.role_worker import endpoint_to_model_config
    from ruainfer.models.molmo.vllm_backend import (
        MolmoSpecWorkerExtension,
        VllmMolmoBackend,
    )

    monkeypatch.setenv("RUAINFER_MOLMO_POINT_NGRAM", "1")
    ep = EndpointConfig.model_validate(
        {
            "backend": "role_worker",
            "api": "grounder",
            "adapter": "molmo",
            "runtime": "vllm",
            "model": "allenai/Molmo2-8B",
            "plugins": ["molmo_point_ngram"],
        }
    )
    model_cfg = endpoint_to_model_config(ep)
    assert model_cfg.speculative.enabled is True
    assert model_cfg.speculative.method == "point_ngram"
    assert model_cfg.speculative.num_speculative_tokens == 7

    captured: dict[str, object] = {}

    class _FakeAsyncEngineArgs:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

    fake_vllm = types.ModuleType("vllm")
    fake_engine = types.ModuleType("vllm.engine")
    fake_arg_utils = types.ModuleType("vllm.engine.arg_utils")
    fake_arg_utils.AsyncEngineArgs = _FakeAsyncEngineArgs  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.engine", fake_engine)
    monkeypatch.setitem(sys.modules, "vllm.engine.arg_utils", fake_arg_utils)

    backend = object.__new__(VllmMolmoBackend)
    backend.checkpoint = "allenai/Molmo2-8B"
    backend.quantization = "none"
    backend.gpu_memory_utilization = 0.16
    backend.max_model_len = 4096
    backend.max_num_seqs = 8
    backend.mm_processor_cache_gb = 2.0
    backend.speculative_method = None
    backend.num_speculative_tokens = 7
    backend.prompt_lookup_max = 3
    backend.prompt_lookup_min = 2
    backend.enforce_eager = False
    backend._build_engine_args()

    assert captured["speculative_config"] == {
        "method": "ngram",
        "num_speculative_tokens": 7,
        "prompt_lookup_max": 3,
        "prompt_lookup_min": 2,
    }
    expected_ext = (
        f"{MolmoSpecWorkerExtension.__module__}.{MolmoSpecWorkerExtension.__qualname__}"
    )
    assert captured["worker_extension_cls"] == expected_ext
