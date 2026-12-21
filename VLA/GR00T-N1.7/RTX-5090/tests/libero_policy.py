"""Adapt the two RTX 5090 policies to the shared LIBERO-10 simulator."""
from unittest.mock import patch

import numpy as np
import torch

from bench import FIELDS as KEYS
from e2e import Eager

DEFAULT_SEED = 20261212


def fixed_noise():
    return torch.randn((1, 40, 132), generator=torch.Generator().manual_seed(DEFAULT_SEED),
                       dtype=torch.bfloat16)


def obs_from_arrays(images, state, prompt):
    # Runtime and Eager both bind the task prompt at construction.
    if images.shape != (2, 256, 256, 3) or images.dtype != np.uint8 or state.shape != (8,):
        raise ValueError("Invalid LIBERO observation")
    obs = {"video.image": images[0][None, None], "video.wrist_image": images[1][None, None]}
    for i, key in enumerate(KEYS):
        obs["state." + key] = state[i:i + (2 if key == "gripper" else 1)][None, None]
    return obs


class Reference(Eager):
    def infer(self, obs, noise):
        with patch.object(torch, "randn", new=self.initial_noise):
            return super().infer(obs, noise)

    def close(self):
        self.model = None


def policy(variant, checkpoint, prompt):
    if variant == "5090_eager":
        return Reference(checkpoint, prompt)
    from engine import Runtime
    return Runtime(checkpoint, (256, 256), prompt)
