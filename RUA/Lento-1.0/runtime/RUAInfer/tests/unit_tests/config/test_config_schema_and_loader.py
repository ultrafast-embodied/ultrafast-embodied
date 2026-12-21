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

"""Unit tests for strict Pydantic v2 config schema and YAML loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from ruainfer.config import (
    ConfigValidationError,
    RUAInferConfig,
    load_config,
    load_config_dict,
    load_config_yaml,
)


def _minimal_raw_config() -> dict[str, Any]:
    return {
        "name": "test-stack",
        "gateway": {"host": "127.0.0.1", "port": 8080, "cors": True},
        "endpoints": {
            "qwen27b": {
                "backend": "vllm",
                "model": "Qwen/Qwen3.8-27B",
                "port": 33710,
                "gpus": [0],
            },
        },
        "roles": {
            "planner": "qwen27b",
            "observer": "qwen27b",
        },
    }


def test_valid_shared_and_variant_roles() -> None:
    """Shared endpoints, split endpoints, and role.<variant> bindings parse cleanly."""
    raw = _minimal_raw_config()
    raw["endpoints"]["fastseg"] = {
        "backend": "role_worker",
        "api": "segmenter",
        "adapter": "fast_perception",
        "runtime": "torch",
        "model": "FastSAM-x+SigLIP2",
        "port": 29324,
        "gpus": [0],
    }
    raw["endpoints"]["sam3"] = {
        "backend": "role_worker",
        "api": "segmenter",
        "adapter": "sam3",
        "runtime": "torch",
        "model": "facebook/sam3",
        "port": 29325,
        "gpus": [0],
    }
    raw["roles"]["segmenter"] = "fastseg"
    raw["roles"]["segmenter.sam3"] = {
        "endpoint": "sam3",
        "capabilities": ["segment", "point_prompt"],
        "options": {"image_size": 1008},
    }

    cfg = load_config_dict(raw)
    assert cfg.name == "test-stack"
    assert cfg.gateway.resolved_cors_origins() == ["*"]
    assert cfg.roles["planner"].endpoint == "qwen27b"
    assert cfg.roles["observer"].endpoint == "qwen27b"
    assert cfg.roles["segmenter.sam3"].endpoint == "sam3"
    assert cfg.roles["segmenter.sam3"].capabilities == ["segment", "point_prompt"]


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d.__setitem__("hardware", {"profile": "b300"}),
        lambda d: d.__setitem__("models", {}),
        lambda d: d.__setitem__("typo_top_key", 1),
        lambda d: d["gateway"].__setitem__("extra_gw_field", True),
        lambda d: d["endpoints"]["qwen27b"].__setitem__("engine_args", {}),
        lambda d: d["endpoints"]["qwen27b"].__setitem__("tensor_parallel_size", 1),
        lambda d: d["endpoints"]["qwen27b"].__setitem__("model_id", "foo"),
        lambda d: d["roles"].__setitem__(
            "planner", {"endpoint": "qwen27b", "bogus": 1}
        ),
    ],
)
def test_extra_forbid_rejects_typos_and_legacy_keys(mutator: Any) -> None:
    """Any unknown or legacy v1 field fails strictly via extra='forbid'."""
    raw = _minimal_raw_config()
    mutator(raw)
    with pytest.raises(ValidationError):
        RUAInferConfig.model_validate(raw)
    with pytest.raises(ConfigValidationError):
        load_config_dict(raw)


def test_reject_shared_endpoint_with_in_args() -> None:
    """Legacy shared_endpoint_with inside args is explicitly rejected."""
    raw = _minimal_raw_config()
    raw["endpoints"]["qwen27b"]["args"] = {"shared_endpoint_with": "planner"}
    with pytest.raises(ValidationError, match="shared_endpoint_with"):
        RUAInferConfig.model_validate(raw)


def test_reject_unknown_endpoint_in_roles() -> None:
    """Role bindings pointing to an undefined endpoint fail with a clear error."""
    raw = _minimal_raw_config()
    raw["roles"]["grounder"] = "missing_ep"
    with pytest.raises(ValidationError, match="unknown endpoint 'missing_ep'"):
        RUAInferConfig.model_validate(raw)


@pytest.mark.parametrize("bad_role", ["", "Planner", "molmo.", ".leading", "a.b.c"])
def test_reject_invalid_role_names(bad_role: str) -> None:
    """Invalid role names are rejected."""
    raw = _minimal_raw_config()
    raw["roles"][bad_role] = "qwen27b"
    with pytest.raises(ValidationError):
        RUAInferConfig.model_validate(raw)


def test_reject_port_and_socket_collisions() -> None:
    """Port collisions across endpoints, wildcard hosts, and gateway fail loudly."""
    raw = _minimal_raw_config()
    raw["endpoints"]["other"] = {
        "backend": "vllm",
        "model": "Qwen/Qwen3.8-8B",
        "port": 33710,
    }
    with pytest.raises(ValidationError, match="port collision on 33710"):
        RUAInferConfig.model_validate(raw)

    # Collision with gateway port
    raw_gw = _minimal_raw_config()
    raw_gw["endpoints"]["qwen27b"]["port"] = 8080
    with pytest.raises(ValidationError, match="port collision on 8080"):
        RUAInferConfig.model_validate(raw_gw)

    # Wildcard host collision
    raw_wild = _minimal_raw_config()
    raw_wild["endpoints"]["other"] = {
        "backend": "vllm",
        "model": "Qwen/Qwen3.8-8B",
        "host": "0.0.0.0",
        "port": 33710,
    }
    with pytest.raises(ValidationError, match="port collision on 33710"):
        RUAInferConfig.model_validate(raw_wild)

    # Unix socket collision
    raw_sock = _minimal_raw_config()
    raw_sock["endpoints"]["w1"] = {
        "backend": "role_worker",
        "api": "grounder",
        "adapter": "molmo",
        "model": "allenai/Molmo2-8B",
        "unix_socket": "/tmp/ruainfer-g.sock",
    }
    raw_sock["endpoints"]["w2"] = {
        "backend": "role_worker",
        "api": "segmenter",
        "adapter": "sam3",
        "model": "facebook/sam3",
        "unix_socket": "/tmp/ruainfer-g.sock",
    }
    with pytest.raises(ValidationError, match="unix_socket collision"):
        RUAInferConfig.model_validate(raw_sock)


def test_endpoint_backend_and_gpu_constraints() -> None:
    """Backend/API/adapter/TP consistency is strictly enforced."""
    # vllm cannot serve grounder directly
    raw = _minimal_raw_config()
    raw["endpoints"]["qwen27b"]["api"] = "grounder"
    with pytest.raises(ValidationError, match="only serves api='openai'"):
        RUAInferConfig.model_validate(raw)

    # role_worker requires adapter and non-openai api
    raw_rw = _minimal_raw_config()
    raw_rw["endpoints"]["g"] = {
        "backend": "role_worker",
        "api": "grounder",
        "model": "allenai/Molmo2-8B",
    }
    with pytest.raises(ValidationError, match="requires a non-empty 'adapter'"):
        RUAInferConfig.model_validate(raw_rw)

    # tp > len(gpus)
    raw_tp = _minimal_raw_config()
    raw_tp["endpoints"]["qwen27b"]["tp"] = 4
    with pytest.raises(ValidationError, match="exceeds assigned gpus"):
        RUAInferConfig.model_validate(raw_tp)

    # conflicting MPS dirs on same GPU
    raw_mps = _minimal_raw_config()
    raw_mps["endpoints"]["qwen27b"]["mps"] = {
        "enabled": True,
        "pipe_directory": "/tmp/mps-a",
    }
    raw_mps["endpoints"]["molmo"] = {
        "backend": "role_worker",
        "api": "grounder",
        "adapter": "molmo",
        "model": "allenai/Molmo2-8B",
        "gpus": [0],
        "port": 28320,
        "mps": {"enabled": True, "pipe_directory": "/tmp/mps-b"},
    }
    with pytest.raises(ValidationError, match="conflicting CUDA MPS directories"):
        RUAInferConfig.model_validate(raw_mps)


def test_loader_error_cases(tmp_path: Path) -> None:
    """File/YAML loader surfaces clear ConfigValidationError instances."""
    with pytest.raises(ConfigValidationError, match="not found"):
        load_config(tmp_path / "missing.yaml")

    with pytest.raises(ConfigValidationError, match="empty"):
        load_config_yaml("")

    with pytest.raises(ConfigValidationError, match="must be a mapping"):
        load_config_yaml("- just\n- a\n- list\n")

    with pytest.raises(ConfigValidationError, match="failed to parse YAML"):
        load_config_yaml("endpoints: [unclosed")

    bad_file = tmp_path / "bad.yaml"
    bad_file.write_text("name: bad\nunknown_field: 123\n", encoding="utf-8")
    with pytest.raises(ConfigValidationError):
        load_config(bad_file)
