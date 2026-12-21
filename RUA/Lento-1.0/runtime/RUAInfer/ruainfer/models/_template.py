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

"""Template showing how to add a new ModelAdapter for built-in or reserved roles.

Copy this file to ``ruainfer/models/<my_model>.py``, implement ``load()`` with
lazy GPU imports, implement the role-specific methods (e.g. ``act``/``reset`` for
``ModelRole.AM_ACTOR`` or ``invoke`` for ``ModelRole.CUSTOM``), and register
your adapter with ``@register_adapter("<my_model>")``.
"""

from __future__ import annotations

from typing import Any

from ruainfer.core.config import ModelConfig
from ruainfer.core.roles import ModelRole
from ruainfer.models.base import ModelAdapter


class TemplateActionModelAdapter(ModelAdapter):
    """Example adapter implementing the reserved ``am_actor`` role contract."""

    adapter_name = "template_am_actor"
    supported_roles = frozenset({ModelRole.AM_ACTOR, ModelRole.CUSTOM})
    default_capabilities = ("act", "reset")

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        self._state: dict[str, Any] = {}

    def load(self) -> None:
        """Lazily import GPU frameworks and load model checkpoints here."""
        # Example:
        # import torch
        # self._model = ...
        self._loaded = True

    def reset(self, *, episode_id: str | None = None) -> dict[str, Any]:
        """Reset episode-local model state (e.g. action chunk buffers)."""
        self._state.clear()
        return {"ok": True, "episode_id": episode_id}

    def act(
        self,
        observation: dict[str, Any],
        *,
        instruction: str | None = None,
    ) -> dict[str, Any]:
        """Predict an action chunk from an observation using unified conventions."""
        if not self._loaded:
            self.load()
        return {
            "actions": [],
            "instruction": instruction,
            "observation_keys": sorted(observation),
        }
