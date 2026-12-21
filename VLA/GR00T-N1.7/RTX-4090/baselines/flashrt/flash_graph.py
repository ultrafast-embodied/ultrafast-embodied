"""Fresh, explicit full-request adapters. Production kernels remain upstream."""

from pathlib import Path
import ast
import difflib
import inspect
import textwrap
import types
import torch

ROOT: Path | None = None


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    return graph, output


class Recorder:
    def __init__(self, fe, module):
        self.fe, self.module = fe, module

    def __getattr__(self, key):
        target = getattr(self.module, key)
        if key not in [
            "qwen3vl_vit_forward",
            "deepstack_merge_forward",
            "qwen3vl_llm_forward",
            "vlln_forward",
            "vl_self_attn_forward",
        ]:
            return target

        def record(**kwargs):
            def run():
                kwargs["stream"] = torch.cuda.current_stream().cuda_stream
                return target(**kwargs)

            self.fe._recorded_ops.append((key, run, kwargs))
            return run()

        return record


def prepare_backbone_recorder(fe, visual, embedding, inputs):
    """Split production pointer preparation from its per-request operations.

    Generated source and a diff are archived. No previous testing code is read.
    """
    from flash_rt.frontends.torch.groot_n17_rtx_sm89 import _GrootN17FP8BackboneMixin

    precision = "fp8"
    method = _GrootN17FP8BackboneMixin._run_kernel_backbone_fp8
    old_name, pipeline = "_run_kernel_backbone_fp8", "pipeline_rtx_sm89"
    original = textwrap.dedent(inspect.getsource(method))
    source = original.replace("def " + old_name + "(", "def _prepare_recorded_backbone(")
    source = source.replace(
        "from flash_rt.models.groot_n17 import " + pipeline + " as P",
        "from flash_rt.models.groot_n17 import " + pipeline + " as _P\n    P = Recorder(self, _P)",
    )
    source = source.replace(
        'vit_h.copy_(aux["pixel_features"]', 'self._rec_vit_h = vit_h\n    vit_h.copy_(aux["pixel_features"]'
    )
    source = source.replace("Sv * 1024 * 2, 0)", "Sv * 1024 * 2, torch.cuda.current_stream().cuda_stream)")
    source = source.replace(
        "ib[mask] = ds_out[j]",
        "ib.index_copy_(0, self._rec_visual_index, ds_out[j])\n"
        '        self._recorded_ops.append(("deepstack_inject", lambda ib=ib, j=j: '
        "(ib.zero_(), ib.index_copy_(0, self._rec_visual_index, ds_out[j])), {}))",
    )
    source = source.replace(
        'llm_h.copy_(aux["llm_input_embeds"].to(dev).half().reshape(Se, 2048))',
        "self._rec_llm_h = llm_h\n"
        "    def main_merge():\n"
        "        h = self._rec_embedding(self._rec_ids).squeeze(0)\n"
        "        merged = self._rec_visual.merger(vit_h.bfloat16()).to(h.dtype)\n"
        "        h.index_copy_(0, self._rec_visual_index, merged)\n"
        "        llm_h.copy_(h.half())\n"
        "    main_merge()\n"
        '    self._recorded_ops.append(("main_merge_and_text_embed", main_merge, {}))',
    )
    source = source.replace("torch.cuda.synchronize()", "")
    source = source.replace(
        "return vlsa_h.unsqueeze(0)",
        "self._rec_backbone_out = vlsa_h.unsqueeze(0)\n    return self._rec_backbone_out",
    )
    ast.parse(source)
    (ROOT / f"others/scripts/backbone_{precision}_generated.py").write_text(source)
    (ROOT / f"others/evidence/backbone_{precision}_prepare.patch").write_text(
        "".join(
            difflib.unified_diff(
                original.splitlines(True),
                source.splitlines(True),
                fromfile="production_backbone.py",
                tofile=f"backbone_{precision}_generated.py",
            )
        )
    )
    fe._recorded_ops = []
    fe._rec_visual, fe._rec_embedding = visual, embedding
    fe._rec_ids = inputs["input_ids"].clone()
    fe._rec_visual_index = (inputs["input_ids"][0] == 151655).nonzero().flatten()
    namespace = {
        "torch": torch,
        "_FP16": torch.float16,
        "_BF16": torch.bfloat16,
        "_U8": torch.uint8,
        "Recorder": Recorder,
    }
    exec(compile(source, str(ROOT / f"others/scripts/backbone_{precision}_generated.py"), "exec"), namespace)
    return types.MethodType(namespace["_prepare_recorded_backbone"], fe)


def patch_dit_calibration():
    from flash_rt.frontends.torch.groot_n17_thor import GrootN17TorchFrontendThor

    method = GrootN17TorchFrontendThor._calibrate_quantize_dit_ffn
    original = textwrap.dedent(inspect.getsource(method))
    start = original.index("    # Representative inputs:")
    end = original.index("    fp8_layout =", start)
    loop_start = original.index("    for step in range(num_inference_timesteps):", start)
    loop = original[loop_start:end]
    replace = """    act_fc1 = [0.0] * 32
    act_fc2 = [0.0] * 32
    act_qkv = [0.0] * 16
    h_ptr = bufs["dit_h"].data_ptr()
    for _backbone, _state, _noise in self._calibration_frames:
        self._ck_bb_src.copy_(_backbone.reshape(self.Se, 2048).half())
        self._cross_kv_fwd(0)
        self._k_state_in.copy_(_state.reshape(1, 132).bfloat16())
        state_fwd(0)
        self._k_actions.copy_(_noise.reshape(action_horizon, 132).bfloat16())
"""
    source = original[:start] + replace + textwrap.indent(loop, "    ") + original[end:]
    ast.parse(source)
    namespace = dict(method.__globals__)
    exec(compile(source, str(ROOT / "others/scripts/dit_calibration_generated.py"), "exec"), namespace)
    (ROOT / "others/scripts/dit_calibration_generated.py").write_text(source)
    (ROOT / "others/evidence/dit_calibration.patch").write_text(
        "".join(
            difflib.unified_diff(
                original.splitlines(True),
                source.splitlines(True),
                fromfile="production_dit_calibration.py",
                tofile="dit_calibration_generated.py",
            )
        )
    )
    GrootN17TorchFrontendThor._calibrate_quantize_dit_ffn = namespace["_calibrate_quantize_dit_ffn"]


class FullFlashRT:
    def __init__(self, model, inputs_by_frame, aux_by_frame, *, checkpoint, prompt):
        from flash_rt.frontends.torch.groot_n17_rtx_sm89 import GrootN17TorchFrontendRtxSm89
        from flash_rt.core.quant import calibrator

        calibrator.CACHE_DIR = ROOT / "others/cache/new_calibration"
        patch_dit_calibration()
        self.fe = fe = GrootN17TorchFrontendRtxSm89(str(checkpoint), num_views=2, embodiment_tag="libero_sim")
        fe._load_calibration_cache = lambda: None
        fe._warmup_infer = lambda: None
        fe.set_prompt(aux=aux_by_frame[0], prompt=prompt)
        fe.calibrate([aux_by_frame[x] for x in [0, 50, 100, 150]], percentile=100.0)
        self.visual = model.backbone.model.visual
        self.embedding = model.backbone.model.get_input_embeddings()
        self.pos = self.visual.fast_pos_embed_interpolate(inputs_by_frame[20]["image_grid_thw"])
        prepare = prepare_backbone_recorder(fe, self.visual, self.embedding, inputs_by_frame[20])
        fe._backbone_features = prepare(aux_by_frame[20])
        torch.cuda.synchronize()
        self.keep = [fe._kbb_keep, fe._kbb_attn]
        self.ops = list(fe._recorded_ops)
        self.static_inputs = {k: v.clone() for k, v in inputs_by_frame[20].items()}
        self.backbone_graph, self.backbone_out = capture(self.backbone_compute)
        calibration = []
        for frame in [0, 50, 100, 150]:
            self.copy_inputs(inputs_by_frame[frame])
            self.backbone_graph.replay()
            calibration.append(
                (
                    self.backbone_out.clone(),
                    inputs_by_frame[frame]["state"],
                    inputs_by_frame[frame]["_fixed_noise"],
                )
            )
        torch.cuda.synchronize()
        fe._calibration_frames = calibration
        fe._capture_kernel_dit_graphs(num_inference_timesteps=4, action_horizon=40)
        self.copy_inputs(inputs_by_frame[20])
        self.backbone_graph.replay()
        self(inputs_by_frame[20])
        torch.cuda.synchronize()

    def copy_inputs(self, inputs):
        for k, v in inputs.items():
            self.static_inputs[k].copy_(v)

    def backbone_compute(self):
        fe = self.fe
        fe._rec_ids.copy_(self.static_inputs["input_ids"])
        fe._rec_vit_h.copy_(self.visual.patch_embed(self.static_inputs["pixel_values"].bfloat16()) + self.pos)
        for _, fn, _ in self.ops:
            fn()
        return fe._rec_backbone_out

    def __call__(self, inputs, graph=True):
        fe = self.fe
        self.copy_inputs(inputs)
        if graph:
            self.backbone_graph.replay()
        else:
            self.backbone_compute()
        fe._ck_bb_src.copy_(self.backbone_out.reshape(fe.Se, 2048).half())
        fe._k_state_in.copy_(self.static_inputs["state"].reshape(1, 132).bfloat16())
        fe._k_actions.copy_(self.static_inputs["_fixed_noise"].reshape(40, 132).bfloat16())
        if graph:
            fe._k_dit_graph.replay()
        else:
            stream = torch.cuda.current_stream().cuda_stream
            fe._cross_kv_fwd(stream)
            fe._kdit_fwd[0](stream)
            for step in range(4):
                fe._kdit_fwd[1](step, stream)
        return fe._k_actions.float().view(1, 40, 132)
