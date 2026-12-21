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

"""SAM 3.0 model adapter fulfilling the ``segmenter`` role."""

from __future__ import annotations

import hashlib
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ruainfer.core.config import ModelConfig
from ruainfer.core.roles import ModelRole
from ruainfer.media.image_io import decode_image_rgb
from ruainfer.models.base import ModelAdapter
from ruainfer.models.perception_common import (
    DEFAULT_ALLOWED_CATEGORIES,
    decode_bool_mask,
    image_sector,
    mask_to_box_xyxy,
)
from ruainfer.models.registry import register_adapter


def _to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    return value.detach().float().cpu().numpy()


@register_adapter("sam3")
class Sam3Adapter(ModelAdapter):
    """Segmenter adapter wrapping SAM 3.0 with unified ``[x, y]`` pixel coordinates."""

    adapter_name = "sam3"
    supported_roles = frozenset({ModelRole.SEGMENTER})
    default_capabilities = ("segment", "perceive")

    def __init__(
        self,
        config: ModelConfig,
        *,
        segment_fn: Callable[
            [np.ndarray, str | None, list[float] | None, float],
            dict[str, Any],
        ]
        | None = None,
    ) -> None:
        super().__init__(config)
        self._segment_fn = segment_fn
        self._torch: Any = None
        self._model: Any = None
        self._processor: Any = None
        self._device = "cuda"
        self._lock = threading.Lock()
        self._image_digest: str | None = None
        self._image_state: dict[str, Any] | None = None
        if segment_fn is not None:
            self._loaded = True

    def load(self) -> None:
        """Lazily import SAM 3.0 and load the configured checkpoint on GPU."""
        if self._loaded:
            return
        import torch
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        if not torch.cuda.is_available():
            raise RuntimeError("Sam3Adapter requires a CUDA-capable GPU")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        resolved = Path(self.model_id).expanduser().resolve()
        if resolved.is_dir() and (resolved / "sam3.pt").is_file():
            resolved = resolved / "sam3.pt"
        if not resolved.is_file():
            raise FileNotFoundError(f"SAM3 checkpoint not found: {resolved}")

        model = build_sam3_image_model(
            device="cuda",
            checkpoint_path=str(resolved),
            load_from_HF=False,
            enable_inst_interactivity=True,
        )
        self._torch = torch
        self._model = model
        self._processor = Sam3Processor(model, device="cuda", confidence_threshold=0.0)
        self._loaded = True

    def _inference_context(self) -> Any:
        if self._torch is None or not self._device.startswith("cuda"):
            return nullcontext()
        return self._torch.autocast("cuda", dtype=self._torch.bfloat16)

    def _state_for_rgb(self, rgb: np.ndarray) -> dict[str, Any]:
        from PIL import Image

        digest = hashlib.sha256(
            f"{rgb.shape[0]}x{rgb.shape[1]}:".encode("ascii") + rgb.tobytes()
        ).hexdigest()
        if digest == self._image_digest and self._image_state is not None:
            return self._image_state
        pil_img = Image.fromarray(rgb, mode="RGB")
        with self._inference_context():
            state = self._processor.set_image(pil_img)
        self._image_digest = digest
        self._image_state = state
        return state

    @staticmethod
    def _select_top(
        *,
        masks: Any,
        scores: Any,
        boxes: Any,
        min_score: float,
    ) -> dict[str, Any]:
        if masks is None or scores is None:
            return {
                "found": False,
                "score": None,
                "box_xyxy": None,
                "mask": None,
                "mask_shape": None,
                "reason": "SAM3 returned no candidate",
            }
        masks_array = _to_numpy(masks)
        scores_array = _to_numpy(scores).reshape(-1)
        if masks_array.size == 0 or scores_array.size == 0:
            return {
                "found": False,
                "score": None,
                "box_xyxy": None,
                "mask": None,
                "mask_shape": None,
                "reason": "SAM3 returned no candidate",
            }
        if masks_array.ndim == 4 and masks_array.shape[1] == 1:
            masks_array = masks_array[:, 0]
        if masks_array.ndim == 2:
            masks_array = masks_array[None]
        index = int(np.argmax(scores_array))
        score = float(scores_array[index])
        box_xyxy: list[float] | None = None
        if boxes is not None:
            boxes_array = _to_numpy(boxes)
            if boxes_array.ndim >= 2 and index < boxes_array.shape[0]:
                box_xyxy = [float(v) for v in boxes_array[index].reshape(-1)[:4]]
        if score < min_score:
            return {
                "found": False,
                "score": score,
                "box_xyxy": box_xyxy,
                "mask": None,
                "mask_shape": None,
                "reason": f"top score {score:.3f} is below min_score {min_score:.3f}",
            }
        mask = np.ascontiguousarray(masks_array[index] > 0, dtype=bool)
        if mask.ndim != 2 or not mask.any():
            return {
                "found": False,
                "score": score,
                "box_xyxy": box_xyxy,
                "mask": None,
                "mask_shape": None,
                "reason": "SAM3 returned an empty mask",
            }
        if box_xyxy is None:
            box_xyxy = mask_to_box_xyxy(mask)
        return {
            "found": True,
            "score": score,
            "box_xyxy": box_xyxy,
            "mask": mask,
            "mask_shape": [int(mask.shape[0]), int(mask.shape[1])],
            "reason": None,
        }

    def segment(
        self,
        image: Any,
        *,
        text_prompt: str | None = None,
        point_xy: list[float] | tuple[float, float] | None = None,
        min_score: float = 0.2,
    ) -> dict[str, Any]:
        """Segment target by ``text_prompt`` or unified ``point_xy = [x, y]``."""
        has_text = isinstance(text_prompt, str) and bool(text_prompt.strip())
        has_point = point_xy is not None
        if has_text == has_point:
            raise ValueError("provide exactly one of text_prompt or point_xy")
        score_thresh = float(min_score)
        if not 0.0 <= score_thresh <= 1.0:
            raise ValueError("min_score must be between 0 and 1")

        rgb = decode_image_rgb(image)
        height, width = int(rgb.shape[0]), int(rgb.shape[1])

        norm_point: list[float] | None = None
        if has_point:
            if not isinstance(point_xy, (list, tuple)) or len(point_xy) != 2:
                raise ValueError("point_xy must be [x, y]")
            x_val, y_val = float(point_xy[0]), float(point_xy[1])
            if not (0.0 <= x_val < width and 0.0 <= y_val < height):
                raise ValueError(
                    f"point_xy {[x_val, y_val]} is outside image bounds "
                    f"[{width}, {height}]"
                )
            norm_point = [x_val, y_val]

        cleaned_prompt = text_prompt.strip() if has_text else None
        if self._segment_fn is not None:
            with self._lock:
                raw = dict(
                    self._segment_fn(rgb, cleaned_prompt, norm_point, score_thresh)
                )
            mask = raw.get("mask")
            if mask is not None:
                mask = np.ascontiguousarray(mask, dtype=bool)
                raw["mask"] = mask
                raw.setdefault("mask_shape", [int(mask.shape[0]), int(mask.shape[1])])
                if raw.get("box_xyxy") is None:
                    raw["box_xyxy"] = mask_to_box_xyxy(mask)
            return raw

        if not self._loaded:
            self.load()
        with self._lock:
            state = self._state_for_rgb(rgb)
            if cleaned_prompt is not None:
                with self._inference_context():
                    output = self._processor.set_text_prompt(
                        prompt=cleaned_prompt, state=state
                    )
                return self._select_top(
                    masks=output.get("masks"),
                    scores=output.get("scores"),
                    boxes=output.get("boxes"),
                    min_score=score_thresh,
                )
            assert norm_point is not None
            if getattr(self._model, "inst_interactive_predictor", None) is None:
                raise RuntimeError("SAM3 instance interactivity is not enabled")
            point_coords = np.asarray(
                [[norm_point[0], norm_point[1]]], dtype=np.float32
            )
            point_labels = np.asarray([1], dtype=np.int64)
            with self._inference_context():
                masks, scores, _ = self._model.predict_inst(
                    state,
                    point_coords=point_coords,
                    point_labels=point_labels,
                    multimask_output=True,
                )
            return self._select_top(
                masks=masks,
                scores=scores,
                boxes=None,
                min_score=score_thresh,
            )

    def perceive(
        self,
        observation_id: str,
        frames: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Run category-prompted SAM3 perception over one observation's frames."""
        if not isinstance(observation_id, str) or not observation_id:
            raise ValueError("observation_id must be a non-empty string")
        if not isinstance(frames, list) or not frames:
            raise ValueError("frames must be a non-empty list")

        categories = [
            c
            for c in self.config.engine_args.get(
                "allowed_categories", DEFAULT_ALLOWED_CATEGORIES
            )
            if c != "unknown"
        ]
        min_score = float(self.config.engine_args.get("min_score", 0.35))
        min_pixels = int(self.config.engine_args.get("min_mask_pixels", 24))
        started = time.perf_counter()

        per_frame: list[list[dict[str, Any]]] = []
        for item in frames:
            rgb_raw = item.get("rgb", item.get("rgb_png_b64"))
            if rgb_raw is None:
                raise ValueError("each frame requires 'rgb' (or 'rgb_png_b64')")
            rgb = decode_image_rgb(rgb_raw)
            depth_raw = item.get("valid_depth")
            valid_depth = (
                np.ones(rgb.shape[:2], dtype=bool)
                if depth_raw is None
                else decode_bool_mask(depth_raw, expected_shape=rgb.shape[:2])
            )
            regions: list[dict[str, Any]] = []
            for idx, category in enumerate(categories):
                seg = self.segment(rgb, text_prompt=category, min_score=min_score)
                if not seg.get("found") or seg.get("mask") is None:
                    continue
                valid_mask = np.ascontiguousarray(seg["mask"], dtype=bool) & valid_depth
                if int(valid_mask.sum()) < min_pixels:
                    continue
                regions.append(
                    {
                        "score": float(seg["score"]),
                        "valid_mask": valid_mask,
                        "box_xyxy": seg.get("box_xyxy") or mask_to_box_xyxy(valid_mask),
                        "label": {
                            "region_id": f"r{len(regions)}",
                            "category": category,
                            "description": category,
                            "kind": "object",
                        },
                        "matching": {"source": "sam3_text_prompt", "rank": idx},
                        "image_sector": image_sector(valid_mask),
                    }
                )
            per_frame.append(regions)

        return {
            "observation_id": observation_id,
            "frames": per_frame,
            "stats": {
                "observation_id": observation_id,
                "adapter": self.adapter_name,
                "frontend_seconds": time.perf_counter() - started,
                "num_frames": len(frames),
            },
        }
