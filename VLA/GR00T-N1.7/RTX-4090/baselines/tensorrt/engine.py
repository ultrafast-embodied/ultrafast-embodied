"""One whole-model graph around NVIDIA's existing eight TensorRT engines."""

from contextlib import ExitStack
import inspect
import time
import numpy as np
from unittest.mock import patch
import torch
from transformers.feature_extraction_utils import BatchFeature
import trt.trt_model_forward as trt_forward
from common import ROOT, prompt_of, read_obs, noise, save

import trt_policy as native


class FlattenNativeReplay:
    def __init__(self, runner, state):
        self.runner = runner
        self.state = state

    def replay(self):
        self.state.output = self.runner._execute(self.state, cache_outputs=True)


class IndexedLLM(trt_forward.GraphSafeEngine):
    def __init__(self, file, indices):
        super().__init__(file)
        self.indices = indices

    def set_runtime_tensor_shape(self, name, shape):
        if name == "visual_pos_masks":
            return super().set_runtime_tensor_shape("visual_token_indices", self.indices.shape)
        return super().set_runtime_tensor_shape(name, shape)

    def forward(self, *args, **kwargs):
        if "visual_pos_masks" in kwargs:
            kwargs.pop("visual_pos_masks")
            kwargs["visual_token_indices"] = self.indices
        return super().forward(*args, **kwargs)


class WholeTRT:
    entry = "NVIDIA Gr00tPolicy.get_action -> 1 whole-model CUDA graph -> 8 native TensorRT engines"
    precision = {
        "vit": "fp32",
        "llm": "bf16",
        "dit": "bf16",
        "quantization": "none",
        "raw_result": "FP32 cast of native BF16",
    }

    def __init__(self, ctx):
        self.ctx = ctx
        self.base = native.NativeTRT(ctx)
        self.policy = self.base.policy
        self.model_obj = self.policy.model
        self.eager = self.model_obj.get_action
        self.runner = self.base.runner
        assert self.model_obj.action_head.get_action is self.runner
        self.bb = self.model_obj.backbone
        self.inner = self.bb.model.model
        first = ctx.io.prepare(ctx.first_obs)
        self.layout = {
            k: first[k].clone() for k in ("input_ids", "image_grid_thw", "attention_mask", "embodiment_id")
        }
        self.inputs = {k: v.cuda().clone() for k, v in first.items()}
        self.base._noise(ctx.first_noise)
        self.positions = self.inner.get_rope_index(
            self.inputs["input_ids"],
            self.inputs["image_grid_thw"],
            video_grid_thw=None,
            attention_mask=self.inputs["attention_mask"],
        )
        assert bool(first["attention_mask"].bool().all())
        trt_forward.assert_grid_thw_matches(
            self.bb._vit_baked_grid_thw, first["image_grid_thw"], source="prepared graph"
        )
        cases = []
        for p in sorted((ctx.root / "inputs/held").glob("*.npz")):
            o = read_obs(p)
            if prompt_of(o) == ctx.prompt:
                cases.append((p, o))
        assert len(cases) == 2
        reference = {}
        for i, (path, obs) in enumerate(cases):
            n = noise(130000 + int(path.name[1:3]) * 13 + i)
            b = self.base.stage(obs, n)
            reference[path.name] = (self.base.model(b).detach().cpu().clone(), self.base.full(obs, n))
        # The same NVIDIA graph-safe Engine wrapper is already used for the six
        # action-side engines. Keep the exact serialized ViT and LLM plans.
        for key in ("vit_engine", "llm_engine"):
            old = getattr(self.bb, key)
            file = old.file
            old.close()
            del old
            if key == "llm_engine":
                indices = first["input_ids"].eq(self.bb._image_token_id).nonzero().contiguous().cuda()
                assert indices.shape == (128, 2)
                replacement = IndexedLLM(str(ROOT / "tensorrt/llm_visual_indices_bf16.engine"), indices)
            else:
                replacement = trt_forward.GraphSafeEngine(file)
            setattr(self.bb, key, replacement)
        self.base._noise(ctx.first_noise)
        self.graph = torch.cuda.CUDAGraph()
        self._capture()
        self.model_obj.get_action = self._public_model
        parity = {}
        for i, (path, obs) in enumerate(cases):
            n = noise(130000 + int(path.name[1:3]) * 13 + i)
            x = self.model(self.stage(obs, n)).cpu()
            expected, old_actions = reference[path.name]
            new_actions = self.full(obs, n)
            same = torch.equal(x, expected)
            same_cpu = old_actions.keys() == new_actions.keys() and all(
                np.array_equal(v, new_actions[k]) for k, v in old_actions.items()
            )
            parity[path.name] = dict(
                bit_identical=same,
                physical_bit_identical=same_cpu,
                max_abs=float((x.float() - expected.float()).abs().max()),
            )
            assert same and same_cpu, (path.name, parity[path.name])
        save(
            ROOT / "receipts/tensorrt-graph-parity" / (cases[0][0].name[:3] + ".json"),
            dict(
                entry=self.entry,
                precision=self.precision,
                checks=parity,
                prompt=ctx.prompt,
                sequence=first["input_ids"].shape[1],
            ),
        )
        print("Full-model graph", self.entry, ctx.prompt, parity, flush=True)

    def _capture(self):
        helper = trt_forward._qwen3_vit_and_scatter
        # Folding only the CPU predicate on the per-prompt attention-mask
        # layout avoids its CUDA -> host .item() during stream capture.
        code = inspect.getsource(helper)
        before = "if not valid_mask.all():"
        assert code.count(before) == 1
        ns = dict(helper.__globals__, _capture_strip_padding=False)
        exec(
            compile(
                code.replace(before, "if _capture_strip_padding:"), "<native-fixed-attention-layout>", "exec"
            ),
            ns,
        )
        # Grid and mask checks occur for every request in _check_layout.
        ns["assert_grid_thw_matches"] = lambda *args, **kwargs: None
        fixed = ns["_qwen3_vit_and_scatter"]

        def masks(ids, inputs_embeds, image_features):
            mask = (ids == self.bb._image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
            return mask, None

        state = self.runner._graph_state
        outer = torch.cuda.current_stream()
        stream = torch.cuda.Stream()
        stream.wait_stream(outer)
        with ExitStack() as stack:
            stack.enter_context(patch.object(trt_forward, "_qwen3_vit_and_scatter", fixed))
            stack.enter_context(patch.object(self.inner, "get_placeholder_mask", masks))
            stack.enter_context(
                patch.object(self.inner, "get_rope_index", lambda *args, **kwargs: self.positions)
            )
            stack.enter_context(patch.object(state, "graph", FlattenNativeReplay(self.runner, state)))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.eager(dict(self.inputs))
            stream.synchronize()
            with torch.cuda.graph(self.graph, stream=stream):
                # The original public policy casts its normalized action to FP32 before D2H.
                self.output = self.eager(dict(self.inputs))["action_pred"].float()
        outer.wait_stream(stream)
        assert self.output.is_cuda and self.output.shape == (1, 40, 132)

    def _check_layout(self, b):
        for k, v in self.layout.items():
            if b[k].device.type != "cpu" or not torch.equal(b[k], v):
                raise ValueError(f"Captured prompt, camera or embodiment differs in {k}")
        for k, dst in self.inputs.items():
            if b[k].shape != dst.shape or b[k].dtype != dst.dtype:
                raise ValueError(f"Input {k} has unexpected geometry or dtype")

    def _bindings(self, b, n=None):
        for k, dst in self.inputs.items():
            dst.copy_(b[k])
        if n is not None:
            self.base._noise(n)

    def _public_model(self, inputs, options=None):
        if options:
            raise ValueError("Only the paired LIBERO rollout options are supported")
        self._check_layout(inputs)
        self._bindings(inputs)
        self.graph.replay()
        return BatchFeature(data={"action_pred": self.output})

    def full(self, obs, noise_cpu):
        assert prompt_of(obs) == self.ctx.prompt
        self.base._noise(noise_cpu)
        return self.policy.get_action(obs)[0]

    def stage(self, obs, noise_cpu):
        assert prompt_of(obs) == self.ctx.prompt
        b = self.ctx.io.prepare(obs)
        self._check_layout(b)
        return self.ctx.io.upload(b, noise_cpu)

    def model(self, staged):
        self._bindings(*staged)
        self.graph.replay()
        return self.output

    def prepare_trace_model(self, staged):
        self._bindings(*staged)
        torch.cuda.synchronize()

    def replay_model(self):
        self.graph.replay()
        return self.output

    def measure_model_ms(self, staged):
        self.prepare_trace_model(staged)
        a = time.perf_counter_ns()
        self.graph.replay()
        torch.cuda.synchronize()
        return (time.perf_counter_ns() - a) / 1e6

    def close(self):
        self.model_obj.get_action = self.eager
        del self.graph
        self.base.close()


def build(ctx):
    return WholeTRT(ctx)
