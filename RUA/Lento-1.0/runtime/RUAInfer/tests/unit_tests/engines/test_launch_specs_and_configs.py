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

"""Unit tests for engine launch specs, v3 lento presets, and Four-Six/benchmark readers."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.e2e.summarize_e2e import summarize_e2e_dir
from benchmarks.inference.summarize_results import collect_inference_summaries
from ruainfer.config import build_deployment_plan, load_config
from ruainfer.core.config import ModelConfig, SpeculativeConfig
from ruainfer.core.errors import ConfigError
from ruainfer.core.roles import ModelRole
from ruainfer.engines import get_engine
from ruainfer.engines.kernels.sm103_blackwell import (
    build_modelopt_mixed_quant_config,
    build_qwen38_quant_layer_spec,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
LENTO_DIR = REPO_ROOT / "configs" / "lento"


def test_lento_yaml_presets_and_deployment_plans() -> None:
    """All official configs/lento/*.yaml presets parse and plan for A800/H100/B300."""
    for name in ("a800_8gpu.yaml", "h100_8gpu.yaml", "b300_1gpu.yaml"):
        cfg_path = LENTO_DIR / name
        assert cfg_path.is_file()
        cfg = load_config(cfg_path)
        plan = build_deployment_plan(cfg, config_path=cfg_path)
        assert plan.stack_name == "lento"
        assert set(plan.endpoints) == {"qwen27b", "molmo", "fastseg"}
        assert set(plan.roles) == {"planner", "observer", "grounder", "segmenter"}
        assert "vllm.entrypoints.openai.api_server" in plan.endpoints["qwen27b"].argv
        assert "ruainfer.endpoint.role_worker" in plan.endpoints["molmo"].argv
        assert "ruainfer.endpoint.role_worker" in plan.endpoints["fastseg"].argv


def test_sglang_and_pytorch_backends() -> None:
    """SGLang and PyTorch backends build launch specs and enforce role constraints."""
    sglang = get_engine("sglang")
    planner = ModelConfig(
        role=ModelRole.PLANNER,
        model_id="Qwen/Qwen3.8-27B",
        engine="sglang",
        port=30000,
        tensor_parallel_size=4,
        speculative=SpeculativeConfig(
            enabled=True, method="mtp", num_speculative_tokens=5
        ),
    )
    sg_spec = sglang.build_launch_spec(planner)
    assert "sglang.launch_server" in sg_spec.command
    assert "--speculative-algorithm" in sg_spec.command

    with pytest.raises(ConfigError, match="planner/observer"):
        sglang.validate_config(
            ModelConfig(
                role=ModelRole.GROUNDER, model_id="allenai/Molmo2-8B", engine="sglang"
            )
        )

    pytorch = get_engine("pytorch")
    am_actor = ModelConfig(
        role=ModelRole.AM_ACTOR,
        model_id="custom/am_actor",
        adapter="template",
        engine="pytorch",
        port=29999,
    )
    am_spec = pytorch.build_launch_spec(am_actor)
    assert "--serve-role" in am_spec.command
    assert "am_actor" in am_spec.command


def test_foursix_metadata_and_archived_result_summarizers() -> None:
    """Four-Six quantization layer specs and archived benchmark readers work on CPU."""
    spec, siblings = build_qwen38_quant_layer_spec(64)
    assert len(spec) == 401
    assert sum(1 for v in spec.values() if v == "NVFP4") == 193
    assert sum(1 for v in spec.values() if v == "FP8") == 208
    assert len(siblings) == 128

    cfg_q, hf_q = build_modelopt_mixed_quant_config(64)
    assert cfg_q["quant_algo"] == "MIXED_PRECISION"
    assert len(hf_q["quantization"]["quantized_layers"]) == 401

    inf_summary = collect_inference_summaries(REPO_ROOT / "benchmarks" / "results")
    assert set(inf_summary.keys()) == {"a800", "h100", "b300"}
    assert len(inf_summary["a800"]) > 0
    assert len(inf_summary["h100"]) > 0

    e2e_summary = summarize_e2e_dir(REPO_ROOT / "benchmarks" / "results" / "e2e")
    assert len(e2e_summary) >= 1
    assert e2e_summary[0]["total"] == 120


def test_minimal_harness_sim_only() -> None:
    """Minimal v3 Robot-Use-Agent harness simulation passes cleanly on CPU."""
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "examples" / "minimal_harness.py"),
            "--sim-only",
        ],
        cwd=str(REPO_ROOT),
        check=True,
        capture_output=True,
        text=True,
    )
    sim_out = json.loads(proc.stdout)
    assert sim_out["mode"] == "sim-only"
    assert sim_out["success"] is True
    assert sim_out["turns"] == 4
    assert [step["tool"] for step in sim_out["trace"]] == [
        "locate_object",
        "grasp",
        "locate_object",
        "place",
    ]
