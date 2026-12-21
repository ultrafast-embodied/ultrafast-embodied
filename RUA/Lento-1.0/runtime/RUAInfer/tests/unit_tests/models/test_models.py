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

"""Pure-CPU unit tests for ``ruainfer.models`` adapters and registry."""

from __future__ import annotations

import numpy as np
import pytest

from ruainfer.core.config import ModelConfig
from ruainfer.core.errors import ConfigError
from ruainfer.core.roles import ModelRole
from ruainfer.models import (
    FastPerceptionAdapter,
    ModelAdapter,
    MolmoAdapter,
    QwenVLMAdapter,
    Sam3Adapter,
    create_adapter,
    get_adapter,
    list_adapters,
)
from ruainfer.models.fast_perception import (
    accepted_label,
    decode_bool_mask,
    encode_bool_mask,
    image_sector,
    mask_to_box_xyxy,
    rank_regions,
    validate_vocabulary,
)
from ruainfer.models.molmo import (
    parse_point,
    parse_surface_point,
    scale_normalized_point,
)
from ruainfer.models.qwen_vlm import normalize_spec_sampling_params


def test_registry_and_role_validation() -> None:
    names = list_adapters()
    assert {"qwen_vlm", "molmo", "fast_perception", "sam3"}.issubset(names)
    assert get_adapter("molmo") is MolmoAdapter
    assert get_adapter("sam3") is Sam3Adapter

    planner_cfg = ModelConfig(role=ModelRole.PLANNER, model_id="Qwen/Qwen3.8-27B")
    assert isinstance(create_adapter(planner_cfg), QwenVLMAdapter)

    grounder_cfg = ModelConfig(role=ModelRole.GROUNDER, model_id="allenai/Molmo2-8B")
    assert isinstance(create_adapter(grounder_cfg), MolmoAdapter)

    sam3_cfg = ModelConfig(role=ModelRole.SEGMENTER, model_id="/weights/sam3.pt")
    assert isinstance(create_adapter(sam3_cfg), Sam3Adapter)

    with pytest.raises(ConfigError):
        MolmoAdapter(planner_cfg)
    with pytest.raises(ConfigError):
        create_adapter(ModelConfig(role=ModelRole.AM_ACTOR, model_id="custom/actor"))
    assert issubclass(MolmoAdapter, ModelAdapter)


def test_qwen_vlm_adapter_evict_and_spec_sampling() -> None:
    events: list[tuple[str | None, int | None]] = []
    cfg = ModelConfig(role=ModelRole.PLANNER, model_id="Qwen/Qwen3.8-27B")
    adapter = QwenVLMAdapter(
        cfg,
        evict_fn=lambda ep, turn: events.append((ep, turn)) or {"evicted_rounds": 1},
    )
    adapter.load()
    assert adapter.is_loaded
    res = adapter.evict(episode_id="ep-1", turn=4)
    assert res["ok"] is True
    assert res["evicted_rounds"] == 1
    assert events == [("ep-1", 4)]
    assert adapter.describe()["evictions_recorded"] == 1

    class _Params:
        def __init__(self, temperature: float) -> None:
            self.temperature = temperature
            self.top_k = 20
            self.min_p = 0.05
            self.presence_penalty = 0.2
            self.frequency_penalty = 0.1
            self.repetition_penalty = 1.1
            self.logprobs = None
            self.prompt_logprobs = None

    p_sampled = normalize_spec_sampling_params(_Params(0.8))
    assert (p_sampled.temperature, p_sampled.top_k, p_sampled.min_p) == (0.8, 0, 0.0)
    p_greedy = normalize_spec_sampling_params(_Params(0.0))
    assert (p_greedy.temperature, p_greedy.top_k, p_greedy.min_p) == (0.0, 0, 0.0)


def test_molmo_adapter_grounding_coords_and_verify() -> None:
    assert parse_point('<points coords="1 1 250 500">obj</points>') == (250.0, 500.0)
    assert parse_surface_point('<point coords="1 100 900">s</point>') == (100.0, 900.0)
    # Non-square image: width=320 (x/col), height=200 (y/row).
    assert scale_normalized_point((250.0, 500.0), 320, 200) == [80.0, 100.0]
    assert scale_normalized_point((1000.0, 1000.0), 320, 200, clamp=True) == [
        319.0,
        199.0,
    ]

    cfg = ModelConfig(role=ModelRole.GROUNDER, model_id="allenai/Molmo2-8B")

    def fake_generate(image: object, prompt: str, max_tokens: int, skip: bool) -> str:
        del image, max_tokens, skip
        if "Is this surface part of" in prompt or "Answer yes or no" in prompt:
            return "Yes"
        return '<points coords="1 1 500 250">target</points>'

    adapter = MolmoAdapter(cfg, generate_fn=fake_generate)
    rgb = np.zeros((200, 320, 3), dtype=np.uint8)

    g_point = adapter.ground(rgb, "red mug", mode="point")
    assert g_point["found"] is True
    assert g_point["point_xy"] == [160.0, 50.0]
    assert g_point["image_size"] == [320, 200]

    g_surf = adapter.ground(rgb, "mug handle", mode="surface")
    assert g_surf["found"] is True
    assert g_surf["point_xy"] == [160.0, 50.0]

    v = adapter.verify(rgb, "red mug", point_xy=[160.0, 50.0], isolated=True)
    assert v["verified"] is True
    assert v["point_xy"] == [160.0, 50.0]


def test_fast_perception_adapter_and_helpers() -> None:
    vocab = validate_vocabulary(["bowl", "mug", "unknown"])
    assert vocab == ["bowl", "mug", "unknown"]
    scores = np.array([[0.8, 0.2, 0.1]], dtype=np.float32)
    ranked = rank_regions(scores, ["bowl", "mug"], reject_margin=0.05)
    assert ranked[0]["category"] == "bowl"
    assert accepted_label(ranked[0], "negative_only") == "bowl"

    mask = np.zeros((40, 60), dtype=bool)
    mask[10:20, 42:58] = True
    assert mask_to_box_xyxy(mask) == [42.0, 10.0, 58.0, 20.0]
    assert image_sector(mask)["horizontal"] == "right"
    encoded = encode_bool_mask(mask)
    assert np.array_equal(decode_bool_mask(encoded, expected_shape=(40, 60)), mask)

    def fake_perceive(
        observation_id: str, items: list[tuple[np.ndarray, np.ndarray]]
    ) -> tuple[list[list[dict[str, object]]], dict[str, object]]:
        del observation_id
        frames_out = []
        for _rgb, valid_depth in items:
            m1 = np.zeros_like(valid_depth, dtype=bool)
            m1[10:25, 30:50] = True
            frames_out.append(
                [
                    {
                        "score": 0.91,
                        "valid_mask": m1 & valid_depth,
                        "label": {
                            "region_id": "r0",
                            "category": "bowl",
                            "description": "bowl",
                            "kind": "object",
                        },
                        "matching": {
                            "top3": [{"label": "bowl", "cosine": 0.85}],
                            "negative_max_cosine": 0.1,
                        },
                        "image_sector": image_sector(m1),
                    }
                ]
            )
        return frames_out, {"frontend_seconds": 0.002}

    cfg = ModelConfig(role=ModelRole.SEGMENTER, model_id="FastSAM-x+SigLIP2")
    adapter = FastPerceptionAdapter(cfg, perceive_fn=fake_perceive)
    rgb = np.zeros((40, 60, 3), dtype=np.uint8)

    # point_xy = [x, y] = [col, row] inside [30:50, 10:25]
    seg_hit = adapter.segment(rgb, point_xy=[35.0, 15.0], min_score=0.2)
    assert seg_hit["found"] is True
    assert seg_hit["box_xyxy"] == [30.0, 10.0, 50.0, 25.0]

    seg_miss = adapter.segment(rgb, point_xy=[5.0, 5.0], min_score=0.2)
    assert seg_miss["found"] is False

    seg_text = adapter.segment(rgb, text_prompt="bowl", min_score=0.2)
    assert seg_text["found"] is True

    with pytest.raises(ValueError):
        adapter.segment(rgb, point_xy=[70.0, 10.0])


def test_sam3_adapter_unified_point_xy() -> None:
    seen_points: list[list[float] | None] = []

    def fake_segment(
        rgb: np.ndarray,
        text_prompt: str | None,
        point_xy: list[float] | None,
        min_score: float,
    ) -> dict[str, object]:
        del text_prompt, min_score
        seen_points.append(point_xy)
        mask = np.zeros(rgb.shape[:2], dtype=bool)
        mask[5:15, 20:45] = True
        return {"found": True, "score": 0.93, "mask": mask}

    cfg = ModelConfig(role=ModelRole.SEGMENTER, model_id="/weights/sam3.pt")
    adapter = Sam3Adapter(cfg, segment_fn=fake_segment)
    rgb = np.zeros((30, 50, 3), dtype=np.uint8)

    res = adapter.segment(rgb, point_xy=[42.0, 10.0])
    assert res["found"] is True
    assert seen_points == [[42.0, 10.0]]
    assert res["box_xyxy"] == [20.0, 5.0, 45.0, 15.0]

    with pytest.raises(ValueError):
        adapter.segment(rgb, point_xy=[55.0, 10.0])


def test_molmo_package_split_and_perception_common_decoupling() -> None:
    """Molmo submodules export cleanly and sam3 does not depend on fast_perception."""
    import ast
    from pathlib import Path

    from ruainfer.models.molmo import (
        MolmoAdapter as PkgMolmoAdapter,
    )
    from ruainfer.models.molmo import (
        MolmoSpecWorkerExtension,
        grounding_prompt,
        identity_prompt,
    )
    from ruainfer.models.molmo.adapter import MolmoAdapter as SubMolmoAdapter
    from ruainfer.models.molmo.parsing import parse_point as sub_parse_point
    from ruainfer.models.molmo.prompts import grounding_prompt as sub_grounding_prompt
    from ruainfer.models.molmo.vllm_backend import (
        MolmoSpecWorkerExtension as SubWorkerExt,
    )
    from ruainfer.models.perception_common import (
        DEFAULT_ALLOWED_CATEGORIES,
    )
    from ruainfer.models.perception_common import (
        decode_bool_mask as common_decode_bool_mask,
    )
    from ruainfer.models.perception_common import (
        encode_bool_mask as common_encode_bool_mask,
    )
    from ruainfer.models.perception_common import (
        image_sector as common_image_sector,
    )
    from ruainfer.models.perception_common import (
        mask_to_box_xyxy as common_mask_to_box_xyxy,
    )

    assert PkgMolmoAdapter is SubMolmoAdapter is MolmoAdapter
    assert MolmoSpecWorkerExtension is SubWorkerExt
    assert sub_parse_point is parse_point
    assert sub_grounding_prompt is grounding_prompt
    assert "safe manipulation point" in grounding_prompt("mug", mode="manipulation")
    assert "Yes" in identity_prompt("mug") or "yes" in identity_prompt("mug")
    assert "unknown" in DEFAULT_ALLOWED_CATEGORIES
    assert common_decode_bool_mask is decode_bool_mask
    assert common_encode_bool_mask is encode_bool_mask
    assert common_image_sector is image_sector
    assert common_mask_to_box_xyxy is mask_to_box_xyxy

    sam3_path = Path(__file__).resolve().parents[3] / "ruainfer" / "models" / "sam3.py"
    tree = ast.parse(sam3_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert "fast_perception" not in node.module
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert "fast_perception" not in alias.name
