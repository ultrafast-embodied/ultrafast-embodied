"""FlashRT vision and action graphs for LIBERO."""

import gc
from time import perf_counter_ns

import numpy as np
import torch
from transformers import AutoModel
from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7Config

import flash_graph
from common import prompt_of, read_obs, save


def rows_for_prompt(ctx):
    ids = set()
    for path in (ctx.root / "inputs/calibration").glob("t*_q00.npz"):
        with np.load(path, allow_pickle=False) as x:
            if str(x["prompt"].item()) == ctx.prompt:
                ids.add(int(x["task"]))
    if len(ids) != 1:
        raise ValueError(f"No unique calibration set for {ctx.prompt}: {ids}")
    task = ids.pop()
    records = torch.load(
        ctx.root / "flashrt/calibration" / f"t{task:02d}.pt", map_location="cpu", weights_only=True
    )
    if len(records) != 8 or any(r["prompt"] != ctx.prompt for r in records):
        raise ValueError("Incorrect calibration recordings for the task")
    return task, records


class Backend:
    entry = "FlashRT SM89, single complete CUDA graph"
    precision = {"encoder": "FP8", "dit_hot_path": "FP8", "embodiment_id": 2}

    def __init__(self, ctx):
        self.ctx = ctx
        task, records = rows_for_prompt(ctx)
        work = ctx.root / "flashrt/tasks" / f"t{task:02d}"
        flash_graph.ROOT = work
        for child in ("scripts", "evidence", "cache/new_calibration"):
            (work / "others" / child).mkdir(parents=True, exist_ok=True)

        config = Gr00tN1d7Config.from_pretrained(ctx.checkpoint)
        config.model_name = str(ctx.cosmos)
        model = AutoModel.from_pretrained(
            ctx.checkpoint,
            config=config,
            local_files_only=True,
            transformers_loading_kwargs={"local_files_only": True},
        ).eval()
        qwen = model.backbone.model
        qwen.visual.to(device="cuda", dtype=torch.bfloat16)
        qwen.get_input_embeddings().to(device="cuda", dtype=torch.bfloat16)

        inputs, aux, sources = {}, {}, []
        for archive_slot, record_index in zip((0, 50, 100, 150), (0, 2, 4, 6), strict=True):
            record = records[record_index]
            obs = read_obs(ctx.root / "inputs/calibration" / record["source"])
            n = record["aux"]["initial_noise"].view(1, 40, 132).to(torch.bfloat16)
            inputs[archive_slot] = self.stage(obs, n)
            aux[archive_slot] = record["aux"]
            sources.append(record["source"])
            assert torch.equal(inputs[archive_slot]["input_ids"].cpu(), aux[archive_slot]["input_ids"])
            assert inputs[archive_slot]["image_grid_thw"].cpu().tolist() == [[1, 16, 16]] * 2
        # The graph uses slot 20 to establish tensor shapes and for its setup replay.
        inputs[20], aux[20] = inputs[0], aux[0]
        self.native = flash_graph.FullFlashRT(
            model, inputs, aux, checkpoint=ctx.checkpoint, prompt=ctx.prompt
        )
        assert self.native.fe._embodiment_id == 2
        assert self.native.fe._DIT_USE_FP8
        del qwen, model
        gc.collect()
        torch.cuda.empty_cache()

        # Use the existing non-replay entry to record its original operations into
        # one graph, including the transfers between its vision and action graphs
        # and the final FP32 conversion. Request input buffers keep stable addresses.
        self.native.copy_inputs(inputs[0])
        self.graph, self.output = flash_graph.capture(
            lambda: self.native(self.native.static_inputs, graph=False)
        )
        assert (
            self.output.is_cuda and self.output.shape == (1, 40, 132) and self.output.dtype == torch.float32
        )
        deltas = []
        for key in (0, 100, 0):
            expected = self.native(inputs[key], graph=True).clone()
            current = self.model(inputs[key])
            delta = (expected - current).abs().max().item()
            deltas.append(delta)
            if not torch.equal(expected, current):
                raise RuntimeError(f"Whole graph differs from the native graph pair, max_abs={delta}")
        save(
            work / "setup_checks.json",
            {
                "entry": self.entry,
                "prompt": ctx.prompt,
                "calibration_sources": sources,
                "calibration_percentile": 100.0,
                "views": 2,
                "sequence": inputs[0]["input_ids"].shape[-1],
                "original_dual_vs_single_max_abs": deltas,
                "raw_output": "(1,40,132) FP32 CUDA",
            },
        )
        print(self.entry, "dual/whole max_abs", deltas, "calibration", sources, flush=True)

    def stage(self, obs, noise_cpu):
        assert prompt_of(obs) == self.ctx.prompt
        batch, latent = self.ctx.io.upload(self.ctx.io.prepare(obs), noise_cpu)
        return {**batch, "_fixed_noise": latent}

    def model(self, staged):
        self.native.copy_inputs(staged)
        self.graph.replay()
        return self.output

    def prepare_trace_model(self, staged):
        self.native.copy_inputs(staged)
        torch.cuda.synchronize()

    def replay_model(self):
        self.graph.replay()
        return self.output

    def measure_model_ms(self, staged):
        self.prepare_trace_model(staged)
        start = perf_counter_ns()
        self.graph.replay()
        torch.cuda.synchronize()
        return (perf_counter_ns() - start) / 1e6

    def full(self, obs, noise_cpu):
        return self.ctx.io.decode(self.model(self.stage(obs, noise_cpu)), obs)


def build(ctx):
    return Backend(ctx)
