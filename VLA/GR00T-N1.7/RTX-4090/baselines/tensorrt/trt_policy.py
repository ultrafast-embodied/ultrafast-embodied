"""NVIDIA full-pipeline TensorRT deployment with its public policy and native executor."""

import time
import torch
from common import prompt_of
from gr00t.policy.gr00t_policy import Gr00tPolicy
from gr00t.deployment.modes import InferenceMode
from trt.trt_model_forward import setup_tensorrt_engines, close_tensorrt_engines


class NativeTRT:
    def __init__(self, ctx):
        self.ctx = ctx
        self.policy = Gr00tPolicy("LIBERO_PANDA", str(ctx.checkpoint), device="cuda:0")
        self.model_obj = self.policy.model
        self.slot = torch.empty_like(ctx.first_noise, device="cuda")
        self.slot.copy_(ctx.first_noise)
        self.model_obj.action_head.init_actions = self.slot
        engines = ctx.root / "tensorrt/deploy/engines"
        assert len(list(engines.glob("*.engine"))) == 8
        setup_tensorrt_engines(self.policy, str(engines), mode=InferenceMode.n17_full_pipeline)
        self.runner = self.model_obj.action_head._trt_optimization_runner
        assert self.runner is not None and self.model_obj.backbone.vit_engine is not None
        self.model(self.stage(ctx.first_obs, ctx.first_noise))
        assert self.runner._graph_state is not None and not self.runner._capture_failed
        self.entry = "NVIDIA Gr00tPolicy.get_action -> setup_tensorrt_engines(n17_full_pipeline) -> native optimized action head"
        self.precision = dict(
            vit=str(self.model_obj.backbone.vit_engine.dtype_of("pixel_values")),
            llm="bf16",
            dit="bf16",
            quantization="none",
        )
        print(self.entry, self.precision, ctx.prompt, flush=True)

    def _noise(self, source):
        self.slot.copy_(source)
        state = self.runner._graph_state
        if state is not None and state.initial_actions.data_ptr() != self.slot.data_ptr():
            state.initial_actions.copy_(self.slot)

    def stage(self, obs, noise_cpu):
        assert prompt_of(obs) == self.ctx.prompt
        return self.ctx.io.upload(self.ctx.io.prepare(obs), noise_cpu)

    def model(self, staged):
        batch, latent = staged
        self._noise(latent)
        return self.model_obj.get_action(dict(batch))["action_pred"]

    def measure_model_ms(self, staged):
        # The fixed noise is an input. Refresh the native graph's persistent
        # input before the model-only image-embedding boundary.
        batch, latent = staged
        self._noise(latent)
        torch.cuda.synchronize()
        begin = time.perf_counter_ns()
        raw = self.model_obj.get_action(dict(batch))["action_pred"]
        torch.cuda.synchronize()
        finish = time.perf_counter_ns()
        assert raw.is_cuda and raw.shape == (1, 40, 132)
        return (finish - begin) / 1e6

    def full(self, obs, noise_cpu):
        assert prompt_of(obs) == self.ctx.prompt
        self._noise(noise_cpu)
        actions, _ = self.policy.get_action(obs)
        return actions

    def close(self):
        close_tensorrt_engines(self.policy)


def build(ctx):
    return NativeTRT(ctx)
