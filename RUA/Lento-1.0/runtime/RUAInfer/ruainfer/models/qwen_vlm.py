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

"""Qwen VLM adapter for OpenAI-compatible ``planner`` and ``observer`` roles."""

from __future__ import annotations

import time
from typing import Any, Callable

from ruainfer.core.config import ModelConfig
from ruainfer.core.roles import ModelRole
from ruainfer.models.base import ModelAdapter
from ruainfer.models.registry import register_adapter


def normalize_spec_sampling_params(params: Any) -> Any:
    """Normalize unsupported sampling params onto fused SM103a SpecSampler constraints.

    Blackwell SM103a DFlash2 SpecSampler natively supports both greedy
    (``temperature == 0.0``) and arbitrary positive temperatures (``0.0 < T <= 2.0``),
    so client ``temperature`` and ``top_p`` are preserved while unsupported
    top-k/min-p/penalties are cleared unless logprobs are requested.
    """
    if (
        0.0 <= float(getattr(params, "temperature", 0.0)) <= 2.0
        and getattr(params, "logprobs", None) is None
        and getattr(params, "prompt_logprobs", None) is None
    ):
        params.top_k = 0
        params.min_p = 0.0
        params.presence_penalty = 0.0
        params.frequency_penalty = 0.0
        params.repetition_penalty = 1.0
    return params


@register_adapter("qwen_vlm")
class QwenVLMAdapter(ModelAdapter):
    """Adapter managing Qwen3 / Qwen3.8 VLM serving metadata and KV eviction hooks."""

    adapter_name = "qwen_vlm"
    supported_roles = frozenset({ModelRole.PLANNER, ModelRole.OBSERVER})
    default_capabilities = (
        "chat_completions",
        "completions",
        "kv_eviction",
        "prefix_caching",
    )

    def __init__(
        self,
        config: ModelConfig,
        *,
        evict_fn: Callable[[str | None, int | None], dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(config)
        self._evict_fn = evict_fn
        self._eviction_events: list[dict[str, Any]] = []

    def load(self) -> None:
        """Mark the Qwen VLM adapter ready; actual weights live in the engine process."""
        self._loaded = True

    def evict(
        self,
        *,
        episode_id: str | None = None,
        turn: int | None = None,
        mode: str = "whole_round",
    ) -> dict[str, Any]:
        """Trigger best-effort KV/prefix eviction at round or episode boundaries."""
        record: dict[str, Any] = {
            "ok": True,
            "role": self.role.value,
            "model_id": self.model_id,
            "episode_id": episode_id,
            "turn": turn,
            "mode": mode,
            "timestamp": time.time(),
        }
        if self._evict_fn is not None:
            hook_result = self._evict_fn(episode_id, turn)
            if isinstance(hook_result, dict):
                record.update(hook_result)
        self._eviction_events.append(record)
        return record

    def describe(self) -> dict[str, Any]:
        """Return adapter metadata including speculative and quantization settings."""
        base = super().describe()
        base.update(
            {
                "speculative": {
                    "enabled": self.config.speculative.enabled,
                    "method": self.config.speculative.method,
                    "draft_model": self.config.speculative.draft_model,
                    "num_speculative_tokens": (
                        self.config.speculative.num_speculative_tokens
                    ),
                },
                "quantization": {
                    "method": self.config.quantization.method,
                    "kv_cache_dtype": self.config.quantization.kv_cache_dtype,
                    "ssm_cache_dtype": self.config.quantization.ssm_cache_dtype,
                },
                "evictions_recorded": len(self._eviction_events),
            }
        )
        return base
