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

from __future__ import annotations

from typing import Any

from .kernels import DeployKernels


class DeployWorkerExtension:
    """vLLM's worker extension of a deploy server: the model family's deploy kernels installed in each worker."""

    def __new__(cls, **kwargs: Any) -> DeployWorkerExtension:
        instance = super().__new__(cls)

        # before the worker builds its model (the config's kernels, which DeployServer names)
        kernels = DeployKernels.from_env()
        if kernels is not None:
            kernels.install_worker(kwargs["vllm_config"])

        return instance
