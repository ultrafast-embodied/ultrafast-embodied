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

"""vLLM V1 async backend, overlay helper, and point-template speculative extension for Molmo2."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import os
import threading
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger("ruainfer.models.molmo")

_POINT_STOP_STRINGS = ['">', "'>", "</points>", "</point>", "/>"]


def prepare_max_crops_overlay(checkpoint: str, max_crops: int | None) -> str:
    """Create a zero-copy symlink overlay overriding ``preprocessor_config.json`` ``max_crops``."""
    if max_crops is None:
        return checkpoint
    if max_crops < 1:
        raise ValueError(f"max_crops must be >= 1, got {max_crops}")
    src = Path(checkpoint).resolve()
    preproc_path = src / "preprocessor_config.json"
    if not preproc_path.is_file():
        return checkpoint
    cfg = json.loads(preproc_path.read_text())
    if cfg.get("max_crops") == max_crops:
        return checkpoint
    overlay_root = (
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        / "ruainfer"
        / "molmo_overlays"
    )
    overlay = overlay_root / f"{src.name}_maxcrops{max_crops}"
    overlay.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.name == "preprocessor_config.json":
            continue
        dst = overlay / item.name
        if dst.is_symlink():
            if dst.resolve() != item.resolve():
                dst.unlink()
                dst.symlink_to(item)
        elif not dst.exists():
            dst.symlink_to(item)
    cfg["max_crops"] = int(max_crops)
    tmp = overlay / f"preprocessor_config.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(cfg, indent=2) + "\n")
    tmp.replace(overlay / "preprocessor_config.json")
    return str(overlay)


class MolmoSpecWorkerExtension:
    """vLLM worker extension adding lossless Molmo2 point-template proposals onto NgramProposer.

    Every Molmo2 point coordinate response has the exact 16-token Qwen3 structure:
      [27('<'), 7706('points'), 23897(' coords'), 428('="'), 16('1'), 220(' '),
       16('1'), 220(' '), d1, d2, d3, 220(' '), d4, d5, d6, 755('">')]
    Proposing the 7-token header after '<', ' ' after 3 X digits, and '">' after 3 Y digits
    cuts decode steps from 16 -> ~7 with 0.00 px accuracy loss (exact greedy verification).
    """

    _POINT_PREFIX = [7706, 23897, 428, 16, 220, 16, 220]
    _DIGITS = frozenset(range(15, 25))

    def __new__(cls, **kwargs: Any) -> MolmoSpecWorkerExtension:
        inst = super().__new__(cls)
        cls._patch_ngram_proposer()
        return inst

    @classmethod
    def _patch_ngram_proposer(cls) -> None:
        from vllm.v1.spec_decode.ngram_proposer import NgramProposer

        if getattr(NgramProposer, "_ruainfer_molmo_point_patched", False):
            return

        prefix = cls._POINT_PREFIX
        digits = cls._DIGITS

        def propose(
            self: Any,
            num_speculative_tokens: int,
            sampled_token_ids: list[list[int]],
            num_tokens_no_spec: np.ndarray,
            token_ids_cpu: np.ndarray,
            slot_mappings: Any = None,
        ) -> list[list[int]]:
            del slot_mappings
            drafts: list[list[int]] = []
            for i, sampled_ids in enumerate(sampled_token_ids):
                if not sampled_ids:
                    drafts.append([])
                    continue
                n = int(num_tokens_no_spec[i])
                if n <= 0 or n >= self.max_model_len:
                    drafts.append([])
                    continue
                last = int(token_ids_cpu[i, n - 1])
                if last == 27:  # '<'
                    drafts.append(prefix[:num_speculative_tokens])
                elif (
                    n >= 5
                    and int(token_ids_cpu[i, n - 5]) == 16
                    and int(token_ids_cpu[i, n - 4]) == 220
                    and int(token_ids_cpu[i, n - 3]) in digits
                    and int(token_ids_cpu[i, n - 2]) in digits
                    and last in digits
                ):
                    drafts.append([220])
                elif (
                    n >= 4
                    and int(token_ids_cpu[i, n - 4]) == 220
                    and (n < 5 or int(token_ids_cpu[i, n - 5]) != 16)
                    and int(token_ids_cpu[i, n - 3]) in digits
                    and int(token_ids_cpu[i, n - 2]) in digits
                    and last in digits
                ):
                    drafts.append([755])
                else:
                    drafts.append([])
            return drafts

        NgramProposer.propose = propose  # type: ignore[method-assign]
        NgramProposer._ruainfer_molmo_point_patched = True  # type: ignore[attr-defined]
        logger.info(
            "Installed MolmoSpecWorkerExtension lossless point-template proposer"
        )


class VllmMolmoBackend:
    """Thread-safe async vLLM V1 runner for Molmo2 (supports NVFP4 + point_ngram)."""

    def __init__(
        self,
        checkpoint: str,
        *,
        quantization: str = "none",
        gpu_memory_utilization: float = 0.14,
        max_model_len: int = 4096,
        max_num_seqs: int = 8,
        mm_processor_cache_gb: float = 2.0,
        speculative_method: str | None = None,
        num_speculative_tokens: int = 7,
        prompt_lookup_max: int = 3,
        prompt_lookup_min: int = 2,
        enforce_eager: bool = False,
        local_files_only: bool = True,
        max_image_cache: int = 32,
        warmup: bool = True,
    ) -> None:
        self.checkpoint = self._resolve_checkpoint(checkpoint, quantization)
        self.quantization = quantization
        self.gpu_memory_utilization = float(gpu_memory_utilization)
        self.max_model_len = int(max_model_len)
        self.max_num_seqs = int(max_num_seqs)
        self.mm_processor_cache_gb = float(mm_processor_cache_gb)
        resolved_spec = speculative_method
        if (
            resolved_spec is None
            and os.environ.get("RUAINFER_MOLMO_POINT_NGRAM") == "1"
        ):
            resolved_spec = "point_ngram"
        self.speculative_method = resolved_spec
        self.num_speculative_tokens = int(num_speculative_tokens or 7)
        self.prompt_lookup_max = int(prompt_lookup_max or 3)
        self.prompt_lookup_min = int(prompt_lookup_min or 2)
        self.enforce_eager = bool(enforce_eager)
        self.local_files_only = bool(local_files_only)

        self._image_cache_max = max(1, int(max_image_cache))
        self._image_cache: OrderedDict[str, tuple[Any, int, int]] = OrderedDict()
        self._image_cache_lock = threading.Lock()

        self._prompt_prefix, self._prompt_suffix = self._resolve_chat_wrapper(
            self.checkpoint, local_files_only=self.local_files_only
        )

        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._init_error: BaseException | None = None
        self._engine: Any = None
        self._thread = threading.Thread(
            target=self._run_loop, name="ruainfer-molmo-vllm", daemon=True
        )
        self._thread.start()
        self._ready.wait()
        if self._init_error is not None:
            raise RuntimeError(
                f"failed to initialize Molmo vLLM engine: {self._init_error}"
            ) from self._init_error

        if warmup:
            self._warmup()

    @staticmethod
    def _resolve_checkpoint(checkpoint: str, quantization: str) -> str:
        qmode = (quantization or "none").lower()
        p = Path(checkpoint)
        if qmode in {"nvfp4", "w4a16_nvfp4"}:
            cfg_path = p / "config.json"
            has_qcfg = False
            if cfg_path.is_file():
                try:
                    has_qcfg = "quantization_config" in json.loads(cfg_path.read_text())
                except Exception:
                    has_qcfg = False
            if not has_qcfg:
                sibling = Path(str(p).rstrip("/") + "-NVFP4")
                if (sibling / "config.json").is_file():
                    logger.info("Auto-resolved Molmo2 NVFP4 checkpoint: %s", sibling)
                    return str(sibling)
        return checkpoint

    @staticmethod
    def _has_serialized_quant_config(checkpoint: str) -> bool:
        cfg_path = Path(checkpoint) / "config.json"
        if not cfg_path.is_file():
            return False
        try:
            return "quantization_config" in json.loads(cfg_path.read_text())
        except Exception:
            return False

    @staticmethod
    def _resolve_chat_wrapper(
        checkpoint: str, *, local_files_only: bool = True
    ) -> tuple[str, str]:
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                checkpoint,
                trust_remote_code=True,
                local_files_only=local_files_only,
            )
            sentinel = "__RUAINFER_MOLMO_PROMPT_SENTINEL__"
            rendered = tokenizer.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": sentinel},
                            {"type": "image"},
                        ],
                    }
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            if sentinel in rendered:
                prefix, suffix = rendered.split(sentinel, 1)
                return prefix, suffix
        except Exception as exc:
            logger.warning("Falling back to default Molmo2 chat wrapper (%s)", exc)
        return "<|image|><|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n"

    def _build_engine_args(self) -> Any:
        from vllm.engine.arg_utils import AsyncEngineArgs

        kwargs: dict[str, Any] = {
            "model": self.checkpoint,
            "trust_remote_code": True,
            "dtype": "bfloat16",
            "tensor_parallel_size": 1,
            "max_model_len": self.max_model_len,
            "max_num_seqs": self.max_num_seqs,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "enable_prefix_caching": True,
            "mm_processor_cache_gb": self.mm_processor_cache_gb,
            "limit_mm_per_prompt": {"image": 1, "video": 0},
            "enforce_eager": self.enforce_eager,
            "disable_log_stats": True,
            "seed": 0,
        }
        if not self.enforce_eager:
            sizes = [s for s in (1, 2, 4, 8, 16) if s <= max(self.max_num_seqs, 8)]
            kwargs["compilation_config"] = {
                "cudagraph_mode": "FULL_AND_PIECEWISE",
                "cudagraph_capture_sizes": sizes,
            }

        qmode = (self.quantization or "none").lower()
        has_serialized = self._has_serialized_quant_config(self.checkpoint)
        if has_serialized:
            pass
        elif qmode in {"fp8", "fp8_hybrid"}:
            kwargs["quantization"] = "fp8"
        elif qmode in {"nvfp4", "w4a16_nvfp4"}:
            raise ValueError(
                f"quantization={self.quantization!r} requires a pre-exported "
                f"NVFP4 checkpoint (not found at {self.checkpoint})"
            )
        elif qmode not in {"none", "bf16", ""}:
            raise ValueError(
                f"unsupported Molmo quantization mode: {self.quantization}"
            )

        effective_spec = self.speculative_method
        if (
            effective_spec is None
            and os.environ.get("RUAINFER_MOLMO_POINT_NGRAM") == "1"
        ):
            effective_spec = "point_ngram"

        if effective_spec and effective_spec.lower() not in {
            "none",
            "off",
        }:
            sm = effective_spec.lower()
            if sm == "ngram":
                kwargs["speculative_config"] = {
                    "method": "ngram",
                    "num_speculative_tokens": self.num_speculative_tokens or 5,
                    "prompt_lookup_max": self.prompt_lookup_max or 4,
                    "prompt_lookup_min": self.prompt_lookup_min or 2,
                }
            elif sm == "point_ngram":
                kwargs["speculative_config"] = {
                    "method": "ngram",
                    "num_speculative_tokens": self.num_speculative_tokens or 7,
                    "prompt_lookup_max": self.prompt_lookup_max or 3,
                    "prompt_lookup_min": self.prompt_lookup_min or 2,
                }
                kwargs["worker_extension_cls"] = (
                    f"{MolmoSpecWorkerExtension.__module__}.{MolmoSpecWorkerExtension.__qualname__}"
                )
            elif sm == "suffix":
                kwargs["speculative_config"] = {
                    "method": "suffix",
                    "num_speculative_tokens": self.num_speculative_tokens or 6,
                }
            else:
                raise ValueError(
                    f"unsupported Molmo speculative method: {self.speculative_method}"
                )

        return AsyncEngineArgs(**kwargs)

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        try:
            os.environ.pop("RUAINFER_BLACKWELL_KERNELS", None)
            if (
                self.speculative_method or ""
            ).lower() == "point_ngram" or os.environ.get(
                "RUAINFER_MOLMO_POINT_NGRAM"
            ) == "1":
                os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
            from vllm.v1.engine.async_llm import AsyncLLM

            engine_args = self._build_engine_args()
            self._engine = AsyncLLM.from_engine_args(engine_args)
        except BaseException as exc:
            self._init_error = exc
            self._ready.set()
            return
        self._ready.set()
        self._loop.run_forever()

    def _warmup(self) -> None:
        try:
            from PIL import Image

            dummy = Image.new("RGB", (512, 512), color=(128, 128, 128))
            buf = io.BytesIO()
            dummy.save(buf, format="PNG")
            raw = buf.getvalue()
            warm_uuid = f"__warmup_{hashlib.sha256(raw).hexdigest()[:12]}"
            for w_prompt in (
                "Point to the visible object surface away from edges. Return one point only.",
                "Point to the visible target object surface in this robot camera image, away from edges and occlusions. Return one point only.",
            ):
                fut = asyncio.run_coroutine_threadsafe(
                    self._generate_async(
                        dummy,
                        warm_uuid,
                        w_prompt,
                        16,
                        point_only=True,
                        skip_special_tokens=False,
                    ),
                    self._loop,
                )
                _ = fut.result(timeout=120.0)
            logger.info("Molmo2 vLLM startup warmup completed")
        except Exception as exc:
            logger.warning("Molmo2 startup warmup skipped (%s)", exc)

    def _cache_pil(self, image: Any) -> tuple[Any, str]:
        from PIL import Image

        if isinstance(image, np.ndarray):
            arr = np.ascontiguousarray(image, dtype=np.uint8)
            if arr.ndim != 3 or arr.shape[2] != 3:
                raise ValueError(f"expected HxWx3 RGB array, got {arr.shape}")
            h = hashlib.blake2b(digest_size=16)
            h.update(f"{arr.shape[0]}x{arr.shape[1]}x{arr.shape[2]}:".encode("ascii"))
            h.update(memoryview(arr))
            digest = h.hexdigest()
            with self._image_cache_lock:
                cached = self._image_cache.get(digest)
                if cached is not None:
                    self._image_cache.move_to_end(digest)
                    return cached[0], digest
            pil_img = Image.fromarray(arr, mode="RGB")
            w, height = pil_img.size
        else:
            pil_img = (
                image.convert("RGB")
                if getattr(image, "mode", "RGB") != "RGB"
                else image
            )
            w, height = pil_img.size
            h = hashlib.blake2b(digest_size=16)
            h.update(f"pil:{w}x{height}:".encode("ascii"))
            h.update(pil_img.tobytes())
            digest = h.hexdigest()
            with self._image_cache_lock:
                cached = self._image_cache.get(digest)
                if cached is not None:
                    self._image_cache.move_to_end(digest)
                    return cached[0], digest
        with self._image_cache_lock:
            self._image_cache[digest] = (pil_img, w, height)
            self._image_cache.move_to_end(digest)
            while len(self._image_cache) > self._image_cache_max:
                self._image_cache.popitem(last=False)
        return pil_img, digest

    async def _generate_async(
        self,
        image: Any,
        image_uuid: str,
        prompt: str,
        max_new_tokens: int,
        *,
        point_only: bool = False,
        skip_special_tokens: bool = False,
    ) -> str:
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        full_prompt = f"{self._prompt_prefix}{prompt}{self._prompt_suffix}"
        vllm_input: dict[str, Any] = {
            "prompt": full_prompt,
            "multi_modal_data": {"image": image},
            "multi_modal_uuids": {"image": image_uuid},
        }
        sp_kwargs: dict[str, Any] = {
            "temperature": 0.0,
            "max_tokens": min(int(max_new_tokens), 28)
            if point_only
            else int(max_new_tokens),
            "skip_special_tokens": bool(skip_special_tokens),
            "output_kind": RequestOutputKind.FINAL_ONLY,
        }
        if point_only:
            sp_kwargs["stop"] = _POINT_STOP_STRINGS
            sp_kwargs["include_stop_str_in_output"] = True

        sampling_params = SamplingParams(**sp_kwargs)
        request_id = f"molmo-{uuid.uuid4().hex}"
        final_output = None
        async for out in self._engine.generate(vllm_input, sampling_params, request_id):
            final_output = out
        if final_output is None or not final_output.outputs:
            return ""
        return str(final_output.outputs[0].text)

    def generate(
        self,
        image: Any,
        prompt: str,
        max_new_tokens: int,
        *,
        point_only: bool = False,
        skip_special_tokens: bool = False,
    ) -> str:
        """Synchronously execute one image-text generation request on the vLLM worker."""
        pil_img, digest = self._cache_pil(image)
        fut = asyncio.run_coroutine_threadsafe(
            self._generate_async(
                pil_img,
                digest,
                prompt,
                max_new_tokens,
                point_only=point_only,
                skip_special_tokens=skip_special_tokens,
            ),
            self._loop,
        )
        return fut.result()

    def close(self) -> None:
        """Shut down the background vLLM engine and asyncio event loop."""
        if self._engine is not None:
            try:
                self._engine.shutdown()
            except Exception:
                pass
            self._engine = None
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)
