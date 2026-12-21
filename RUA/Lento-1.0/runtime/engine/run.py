"""Guard the optimized path against accidental vLLM loading."""

import sys


class NoVllm:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] == "vllm" or fullname.endswith(".vllm_backend"):
            raise ModuleNotFoundError(fullname)


sys.meta_path.insert(0, NoVllm())
import torch
from ruainfer.models.ultrafast.lento import Lento
from workload import ROOT, ground_prompt, pixel

__all__ = ["ROOT", "ground_prompt", "pixel", "Lento", "torch"]
