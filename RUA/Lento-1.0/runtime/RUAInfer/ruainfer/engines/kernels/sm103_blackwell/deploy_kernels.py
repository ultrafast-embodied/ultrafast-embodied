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

from typing import TYPE_CHECKING

from ..sm120_rtx.gpu_backend import (
    Rtx5090Nvfp4Fp8KvDeployGpuBackend,
    RtxPro6000Nvfp4Bf16KvDeployGpuBackend,
    RtxPro6000Nvfp4Fp8KvDeployGpuBackend,
)
from .blackwell.gpu_backend import (
    BlackwellBf16DeployGpuBackend,
    BlackwellNvfp4DeployGpuBackend,
)
from .gpu_backend import DeployGpuBackend
from .kernels import DeployKernels
from .logging_utils import get_logger
from .memory_plan import MemoryPlan
from .vllm_gpu_backend import VllmGpuBackend

if TYPE_CHECKING:  # annotations only
    from vllm.config import VllmConfig

logger = get_logger(
    __name__, default_level="INFO"
)  # the backend a worker installs belongs to the server's log


class Qwen3_5DeployKernels(DeployKernels):
    """The vLLM classes and patches of a deploy of a Qwen3.5 (Gated DeltaNet) model, named by kernels: in each process
    the backend of its GPU and its checkpoint."""

    # the backends, in priority order
    GPU_BACKENDS = (
        BlackwellNvfp4DeployGpuBackend,
        BlackwellBf16DeployGpuBackend,
        Rtx5090Nvfp4Fp8KvDeployGpuBackend,
        RtxPro6000Nvfp4Bf16KvDeployGpuBackend,
        RtxPro6000Nvfp4Fp8KvDeployGpuBackend,
    )

    @classmethod
    def configure_server(
        cls, compilation_config: dict, max_num_seqs: int, max_num_batched_tokens: int
    ) -> None:
        cls.select_gpu_backend().configure(
            compilation_config, max_num_seqs, max_num_batched_tokens
        )

    @classmethod
    def install_worker(cls, vllm_config: VllmConfig) -> None:
        gpu_backend = cls.select_gpu_backend(vllm_config)
        logger.info("deploy kernels: %s", gpu_backend.__name__)

        # where vLLM's tensors live, as the config's environment names it: before the worker loads the model
        MemoryPlan.install()
        gpu_backend.install(vllm_config)

    @classmethod
    def select_gpu_backend(
        cls, vllm_config: VllmConfig | None = None
    ) -> type[DeployGpuBackend]:
        """The first GPU backend that supports this process's GPU and, given one, the engine config."""
        return VllmGpuBackend.select(
            cls.GPU_BACKENDS,
            vllm_config,
            "no GPU backend of the deploy kernels fits this server",
        )
