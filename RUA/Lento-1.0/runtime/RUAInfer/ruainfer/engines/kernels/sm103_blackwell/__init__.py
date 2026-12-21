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

"""Blackwell (SM103a/SM120) persistent megakernels and Four-Six NVFP4/FP8 helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .cuda_extension import ensure_cuda_toolkit_on_env
    from .deploy_kernels import Qwen3_5DeployKernels
    from .foursix_quant import (
        E2M1_MAX,
        E4M3_MAX,
        build_modelopt_mixed_quant_config,
        build_qwen38_quant_layer_spec,
        dequantize_nvfp4,
        quantize_fp8_static,
        quantize_nvfp4_foursix,
    )
    from .kernels import DeployKernels
    from .memory_plan import MemoryPlan
    from .worker_extension import DeployWorkerExtension

__all__ = [
    "DeployKernels",
    "DeployWorkerExtension",
    "E2M1_MAX",
    "E4M3_MAX",
    "MemoryPlan",
    "Qwen3_5DeployKernels",
    "build_modelopt_mixed_quant_config",
    "build_qwen38_quant_layer_spec",
    "dequantize_nvfp4",
    "ensure_cuda_toolkit_on_env",
    "quantize_fp8_static",
    "quantize_nvfp4_foursix",
]

_QUANT_EXPORTS = {
    "E2M1_MAX",
    "E4M3_MAX",
    "build_modelopt_mixed_quant_config",
    "build_qwen38_quant_layer_spec",
    "dequantize_nvfp4",
    "quantize_fp8_static",
    "quantize_nvfp4_foursix",
}


def __getattr__(name: str) -> Any:
    if name in _QUANT_EXPORTS:
        from . import foursix_quant

        return getattr(foursix_quant, name)
    if name == "DeployKernels":
        from .kernels import DeployKernels

        return DeployKernels
    if name == "DeployWorkerExtension":
        from .worker_extension import DeployWorkerExtension

        return DeployWorkerExtension
    if name == "MemoryPlan":
        from .memory_plan import MemoryPlan

        return MemoryPlan
    if name == "Qwen3_5DeployKernels":
        from .deploy_kernels import Qwen3_5DeployKernels

        return Qwen3_5DeployKernels
    if name == "ensure_cuda_toolkit_on_env":
        from .cuda_extension import ensure_cuda_toolkit_on_env

        return ensure_cuda_toolkit_on_env
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
