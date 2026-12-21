"""LIBERO inputs for unmodified ApxInf Gr00tPolicy and native PyO3 runtime."""

import ctypes

import numpy as np
import torch

from apxinf.policies.impls.gr00t import Gr00tPolicy, _round_to_bf16

from data import FIELDS, LANG


def raw_observation(obs):
    return {
        "observation/image": obs["video"]["image"][0],
        "observation/wrist_image": obs["video"]["wrist_image"][0],
        "observation/state": {key: value[0] for key, value in obs["state"].items()},
        "prompt": obs["language"][LANG][0][0],
    }


class Backend:
    entry = "ApxInf Gr00tPolicy.infer -> apxinf_py.ModelRunner -> native GR00T W8A8 CUDA"
    precision = {"linear": "W8A8", "raw_action": "BF16", "embodiment_id": 2}

    def __init__(self, ctx):
        self.policy = Gr00tPolicy.from_pretrained(
            ctx.checkpoint,
            backbone=ctx.cosmos,
            embodiment="libero_sim",
            precision="int8",
            device="cuda:0",
        )
        self.action_keys = self.policy.processor.selected_action_keys
        if set(self.action_keys) != set(FIELDS) or self.policy.action_dim != 7:
            raise ValueError(f"Unexpected native LIBERO action fields {self.action_keys}")
        self.scope = ctypes.CDLL(None)
        self.scope.apx_scope_arm.argtypes = []
        self.scope.apx_scope_arm.restype = None
        self.scope.apx_scope_finish.argtypes = [ctypes.POINTER(ctypes.c_int)] * 2
        self.scope.apx_scope_finish.restype = ctypes.c_double

    def full(self, obs, noise_cpu):
        native = self.policy.infer(raw_observation(obs), noise=noise_cpu.float().numpy())
        actions = native["actions"][None]
        return {k: actions[:, :, i : i + 1] for i, k in enumerate(self.action_keys)}

    def stage(self, obs, noise_cpu):
        encoded = self.policy.processor.encode(raw_observation(obs))
        return (
            encoded["pixel_values"],
            encoded["image_grid_thw"],
            encoded["token_ids"],
            encoded["attention_mask"],
            encoded["state"],
            int(encoded["embodiment_id"]),
            _round_to_bf16(noise_cpu.float().numpy()),
        )

    def model(self, staged):
        # For numerical checks only. PyO3 returns CPU FP32 after the native D2H.
        result = self.policy.model_runner._infer_preprocessed(*staged)
        if result.dtype != np.float32 or result.shape != (40, 132):
            raise ValueError(f"Unexpected raw native result {result.shape}, {result.dtype}")
        return torch.from_numpy(result)[None]

    def measure_model_ms(self, staged):
        launches, intervals = ctypes.c_int(), ctypes.c_int()
        self.scope.apx_scope_arm()
        try:
            result = self.policy.model_runner._infer_preprocessed(*staged)
        finally:
            ms = self.scope.apx_scope_finish(ctypes.byref(launches), ctypes.byref(intervals))
        if ms <= 0 or launches.value != 1 or intervals.value != 1:
            raise RuntimeError(
                f"Expected a single native graph and synchronized interval, observed "
                f"{launches.value} launches, {intervals.value} intervals, {ms} ms"
            )
        if result.shape != (40, 132) or result.dtype != np.float32:
            raise ValueError(f"Unexpected raw native result {result.shape}, {result.dtype}")
        return ms

    def close(self):
        self.policy.close()


def build(ctx):
    return Backend(ctx)
