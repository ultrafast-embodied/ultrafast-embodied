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

from ....cuda_extension import CudaExtension


class BlackwellNvfp4DraftExtension(CudaExtension):
    """The DFlash 2 draft's proposal megakernel of blackwell/nvfp4/draft/csrc/ as
    torch.ops.rpent_deploy_blackwell_nvfp4_draft, built at first use."""

    OP_NAMESPACE = "rpent_deploy_blackwell_nvfp4_draft"
    # no fast math: the kernel reproduces the lowerings of vLLM's kernels (div.full, ex2.approx, rsqrt.approx)
    # no -std: torch adds the C++ standard its headers need
    CUDA_FLAGS = ("-O3", "-lineinfo")
    LINK_FLAGS = ()
