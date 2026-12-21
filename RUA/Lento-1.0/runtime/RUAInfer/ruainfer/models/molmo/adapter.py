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

"""Molmo2 ``ModelAdapter`` fulfilling the ``grounder`` role."""

from __future__ import annotations

import threading
from typing import Any, Callable

import numpy as np

from ruainfer.core.config import ModelConfig
from ruainfer.core.roles import ModelRole
from ruainfer.media.image_io import decode_image_pil
from ruainfer.models.base import ModelAdapter
from ruainfer.models.registry import register_adapter

from .parsing import parse_point, parse_surface_point, scale_normalized_point
from .prompts import GroundMode, grounding_prompt, identity_prompt, is_verified_answer
from .vllm_backend import VllmMolmoBackend, prepare_max_crops_overlay


@register_adapter("molmo")
class MolmoAdapter(ModelAdapter):
    """Grounder adapter wrapping Molmo2 via vLLM, HuggingFace Transformers, or mock hook."""

    adapter_name = "molmo"
    supported_roles = frozenset({ModelRole.GROUNDER})
    default_capabilities = ("ground", "ground_surface", "verify")

    def __init__(
        self,
        config: ModelConfig,
        *,
        generate_fn: Callable[[Any, str, int, bool], str] | None = None,
    ) -> None:
        super().__init__(config)
        self._generate_fn = generate_fn
        self._vllm: VllmMolmoBackend | None = None
        self._torch: Any = None
        self._model: Any = None
        self._processor: Any = None
        self._lock = threading.Lock()
        if generate_fn is not None:
            self._loaded = True

    def load(self) -> None:
        """Lazily load Molmo2 on GPU via vLLM or PyTorch/Transformers."""
        if self._loaded:
            return
        max_crops = self.config.engine_args.get("max_crops")
        checkpoint = prepare_max_crops_overlay(self.model_id, max_crops)
        local_only = bool(self.config.engine_args.get("local_files_only", True))

        if (self.config.engine or "").lower() == "vllm":
            spec_cfg = self.config.speculative
            spec_method = spec_cfg.method if spec_cfg.enabled else None
            spec_extra = spec_cfg.extra or {}
            qmode = self.config.quantization.method or "none"
            self._vllm = VllmMolmoBackend(
                checkpoint,
                quantization=qmode,
                gpu_memory_utilization=float(
                    self.config.gpu_memory_utilization or 0.14
                ),
                max_model_len=int(self.config.max_model_len or 4096),
                max_num_seqs=int(self.config.max_num_seqs or 8),
                mm_processor_cache_gb=float(
                    self.config.engine_args.get("mm_processor_cache_gb", 2.0)
                ),
                speculative_method=spec_method,
                num_speculative_tokens=int(spec_cfg.num_speculative_tokens or 7),
                prompt_lookup_max=int(spec_extra.get("prompt_lookup_max", 3)),
                prompt_lookup_min=int(spec_extra.get("prompt_lookup_min", 2)),
                enforce_eager=not bool(self.config.enable_cuda_graph),
                local_files_only=local_only,
            )
            self._loaded = True
            return

        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from transformers.processing_utils import ProcessorMixin

        if not torch.cuda.is_available():
            raise RuntimeError("MolmoAdapter requires a CUDA-capable GPU")

        orig_proc_init = ProcessorMixin.__init__

        def _compat_proc_init(self_proc: Any, *args: Any, **kwargs: Any) -> Any:
            valid = set(getattr(self_proc, "attributes", ())) | {
                "chat_template",
                "audio_tokenizer",
            }
            filtered = {k: v for k, v in kwargs.items() if k in valid}
            return orig_proc_init(self_proc, *args, **filtered)

        ProcessorMixin.__init__ = _compat_proc_init  # type: ignore[method-assign]
        try:
            self._processor = AutoProcessor.from_pretrained(
                checkpoint, trust_remote_code=True, local_files_only=local_only
            )
        finally:
            ProcessorMixin.__init__ = orig_proc_init  # type: ignore[method-assign]

        self._model = (
            AutoModelForImageTextToText.from_pretrained(
                checkpoint,
                trust_remote_code=True,
                local_files_only=local_only,
                dtype=torch.bfloat16,
            )
            .to("cuda")
            .eval()
        )
        self._torch = torch
        self._loaded = True

    def close(self) -> None:
        """Release the underlying vLLM backend if initialized."""
        if self._vllm is not None:
            self._vllm.close()
            self._vllm = None
        self._loaded = False

    def _run_generate(
        self,
        image: Any,
        prompt: str,
        max_tokens: int,
        *,
        skip_special_tokens: bool = False,
        point_only: bool = False,
    ) -> str:
        if self._generate_fn is not None:
            return str(
                self._generate_fn(image, prompt, max_tokens, skip_special_tokens)
            )
        if not self._loaded:
            self.load()
        if self._vllm is not None:
            return self._vllm.generate(
                image,
                prompt,
                max_tokens,
                point_only=point_only,
                skip_special_tokens=skip_special_tokens,
            )
        inputs = self._processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image", "image": image},
                    ],
                }
            ],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
        with self._lock, self._torch.inference_mode():
            generated = self._model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
            )
        return str(
            self._processor.tokenizer.decode(
                generated[0, inputs["input_ids"].shape[1] :],
                skip_special_tokens=skip_special_tokens,
            )
        )

    @staticmethod
    def _unpack_image(image: Any) -> tuple[Any, int, int]:
        if isinstance(image, np.ndarray):
            if image.ndim != 3 or image.shape[2] != 3:
                raise ValueError(f"expected HxWx3 RGB array, got {image.shape}")
            return image, int(image.shape[1]), int(image.shape[0])
        pil_img, width, height, _ = decode_image_pil(image)
        return pil_img, width, height

    def ground(
        self,
        image: Any,
        query: str,
        *,
        mode: GroundMode = "manipulation",
    ) -> dict[str, Any]:
        """Ground ``query`` in ``image`` and return unified ``point_xy = [x, y]``."""
        prompt = grounding_prompt(query, mode=mode)
        require_single = mode in {"native", "surface"}
        img_obj, width, height = self._unpack_image(image)
        answer = self._run_generate(
            img_obj, prompt, 48, skip_special_tokens=False, point_only=True
        )
        normalized = (
            parse_surface_point(answer)
            if mode == "surface"
            else parse_point(answer, require_single=require_single)
        )
        point_xy = (
            scale_normalized_point(normalized, width, height, clamp=require_single)
            if normalized is not None
            else None
        )
        return {
            "found": point_xy is not None,
            "point_xy": point_xy,
            "image_size": [width, height],
            "answer": answer,
            "mode": mode,
        }

    def verify(
        self,
        image: Any,
        query: str | None = None,
        *,
        point_xy: list[float] | tuple[float, float] | None = None,
        isolated: bool = False,
    ) -> dict[str, Any]:
        """Verify candidate identity in ``image`` against optional ``query``."""
        if query is not None and (not isinstance(query, str) or not query.strip()):
            raise ValueError("verification requires a nonempty query when provided")
        cleaned = query.strip() if query is not None else None
        img_obj, _, _ = self._unpack_image(image)
        max_tokens = (
            32 if cleaned is None and not isolated else 20 if cleaned is None else 8
        )
        answer = self._run_generate(
            img_obj,
            identity_prompt(cleaned, isolated=isolated),
            max_tokens,
            skip_special_tokens=True,
            point_only=False,
        )
        norm_point = (
            [float(point_xy[0]), float(point_xy[1])] if point_xy is not None else None
        )
        return {
            "answer": answer,
            "verified": is_verified_answer(answer, cleaned),
            "point_xy": norm_point,
        }
