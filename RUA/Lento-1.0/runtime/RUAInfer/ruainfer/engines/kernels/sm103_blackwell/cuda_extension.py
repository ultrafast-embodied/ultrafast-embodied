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

"""JIT CUDA extension builder for in-tree Qwen3.8 Blackwell megakernels."""

from __future__ import annotations

import inspect
import os
import shutil
from pathlib import Path

import torch


def ensure_cuda_toolkit_on_env() -> None:
    """Ensure ``CUDA_HOME`` and ``nvcc`` are resolvable without hardcoded paths.

    Respects any caller-provided ``CUDA_HOME`` or ``nvcc`` on ``PATH``. When absent,
    falls back to a pip-installed ``nvidia.cu13`` wheel in the active Python env.
    """
    cuda_home = os.environ.get("CUDA_HOME")
    if cuda_home and (Path(cuda_home) / "bin" / "nvcc").is_file():
        nvcc_bin = str(Path(cuda_home) / "bin")
        if nvcc_bin not in os.environ.get("PATH", "").split(os.pathsep):
            os.environ["PATH"] = nvcc_bin + os.pathsep + os.environ.get("PATH", "")
        return
    if shutil.which("nvcc") is not None:
        return
    try:
        import nvidia.cu13  # type: ignore[import-not-found]

        paths = list(getattr(nvidia.cu13, "__path__", []))
        for p in paths:
            cand = Path(p).resolve()
            if (cand / "bin" / "nvcc").is_file():
                os.environ["CUDA_HOME"] = str(cand)
                os.environ["PATH"] = (
                    str(cand / "bin") + os.pathsep + os.environ.get("PATH", "")
                )
                return
    except ImportError:
        pass


class CudaExtension:
    """A GPU backend's CUDA sources (the csrc/ beside its module) as torch.ops.<OP_NAMESPACE>,
    built at first use under TORCH_EXTENSIONS_DIR."""

    OP_NAMESPACE: str
    CUDA_FLAGS: tuple
    HOST_FLAGS = ("-O3",)
    LINK_FLAGS: tuple
    is_loaded = False

    @classmethod
    def load(cls) -> None:
        """Load the extension into this process; the first process on a machine builds it."""
        if cls.is_loaded:
            return

        ensure_cuda_toolkit_on_env()

        from torch.utils.cpp_extension import load

        csrc = Path(inspect.getfile(cls)).resolve().parent / "csrc"

        major, minor = torch.cuda.get_device_capability()
        arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST")
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}a"

        try:
            load(
                name=cls.OP_NAMESPACE,
                sources=[
                    str(path)
                    for pattern in ("*.cpp", "*.cu")
                    for path in sorted(csrc.glob(pattern))
                ],
                extra_cuda_cflags=list(cls.CUDA_FLAGS),
                extra_cflags=list(cls.HOST_FLAGS),
                extra_ldflags=list(cls.LINK_FLAGS),
                is_python_module=False,
            )
        finally:
            if arch_list is None:
                del os.environ["TORCH_CUDA_ARCH_LIST"]
            else:
                os.environ["TORCH_CUDA_ARCH_LIST"] = arch_list

        cls.register_fakes()
        cls.is_loaded = True

    @staticmethod
    def register_fakes() -> None:
        """Register fake implementations of ops that compiled graphs trace."""
