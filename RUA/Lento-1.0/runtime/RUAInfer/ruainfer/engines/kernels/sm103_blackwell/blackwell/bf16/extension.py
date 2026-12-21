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

import os

from ...cuda_extension import CudaExtension


class BlackwellBf16Extension(CudaExtension):
    """The decode megakernel of blackwell/bf16/csrc/ as torch.ops.rpent_deploy_blackwell_bf16, built at first use."""

    OP_NAMESPACE = "rpent_deploy_blackwell_bf16"
    # the variable of a test build's extra nvcc flags, e.g. -DMK_NEG_ACT=5, a numerical negative control
    EXTRA_FLAGS_ENV = "RUAINFER_DEPLOY_EXTRA_CUDA_FLAGS"
    # no fast math: the kernel reproduces the lowerings of the kernels it replaces (div.full, ex2.approx, rsqrt.approx)
    # no -std: torch adds the C++ standard its headers need
    CUDA_FLAGS = ("-O3", "-lineinfo") + tuple(
        os.environ.get(EXTRA_FLAGS_ENV, "").split()
    )
    LINK_FLAGS = ()
