"""LIBERO observation protocol, using each vendor environment's NVIDIA processor."""

import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import torch
from transformers import AutoProcessor
import gr00t.model  # noqa: F401 (register GR00T with Transformers)
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import MessageType
from gr00t.policy.gr00t_policy import Gr00tPolicy, _rec_to_dtype
from data import FIELDS, LANG, observation

ROOT = Path(os.environ["NATIVE_ROOT"])
CHECKPOINT = ROOT / "checkpoint"
COSMOS = ROOT / "nvidia/Cosmos-Reason2-2B"
TAG = EmbodimentTag.LIBERO_PANDA


def noise(seed):
    return torch.randn((1, 40, 132), dtype=torch.bfloat16, generator=torch.Generator().manual_seed(seed))


def read_obs(path):
    with np.load(path, allow_pickle=False) as z:
        return observation(z["images"], z["state"], str(z["prompt"].item()))


def prompt_of(obs):
    return obs["language"][LANG][0][0]


def actions_matrix(actions):
    if set(actions) != set(FIELDS):
        raise ValueError(f"Missing or unexpected actions {actions.keys()}")
    if any(
        v.dtype != np.float32 or v.ndim != 3 or v.shape[:1] != (1,) or v.shape[1] < 8 or v.shape[-1] != 1
        for v in actions.values()
    ):
        raise ValueError(f"Invalid action fields {[(k, v.shape, v.dtype) for k, v in actions.items()]}")
    mat = np.concatenate([actions[k] for k in FIELDS], axis=-1)
    if not np.isfinite(mat).all():
        raise ValueError("Nonfinite action")
    return mat


class CpuIO:
    def __init__(self):
        self.processor = AutoProcessor.from_pretrained(CHECKPOINT, local_files_only=True)
        self.processor.eval()
        self.tag = TAG
        self.carrier = Gr00tPolicy.__new__(Gr00tPolicy)
        self.carrier.processor = self.processor
        self.carrier.embodiment_tag = TAG
        self.carrier.modality_configs = {
            k: v for k, v in self.processor.get_modality_configs()[TAG.value].items() if k != "rl_info"
        }
        self.carrier.language_key = self.carrier.modality_configs["language"].modality_keys[0]
        self.carrier.collate_fn = self.processor.collator

    def prepare(self, obs):
        single = self.carrier._unbatch_observation(obs)[0]
        sample = self.carrier._to_vla_step_data(single)
        item = self.processor([{"type": MessageType.EPISODE_STEP.value, "content": sample}])
        bundle = _rec_to_dtype(self.processor.collator([item]), torch.bfloat16)
        return bundle["inputs"]

    def upload(self, batch, noise_cpu):
        return ({key: val.cuda() for key, val in batch.items()}, noise_cpu.cuda())

    def decode(self, raw, obs):
        result = self.processor.decode_action(raw.float().cpu().numpy(), self.tag, obs["state"])
        return {key: val.astype(np.float32) for key, val in result.items()}


def build_backend(method, obs, first_noise):
    path = Path(__file__).resolve().parents[1] / method / "engine.py"
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(f"native_engine_{method}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ctx = SimpleNamespace(
        root=ROOT,
        checkpoint=CHECKPOINT,
        cosmos=COSMOS,
        prompt=prompt_of(obs),
        first_obs=obs,
        first_noise=first_noise,
        io=CpuIO(),
    )
    return module.build(ctx), ctx


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_name(path.name + f".{os.getpid()}.tmp")
    stage.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    stage.replace(path)
