"""Offline recipe asset preparation; no request scheduling here."""
import json, os
from pathlib import Path
import torch
from engine import CONFIG_DIR
from engine.common.self_gemm import Native
from engine.common.projections import FP8Linear
from engine.dit.layers import QuantizedDiT


def prepare_recipe(owner):
    path = Path(os.environ.get("GR00T_CALIBRATION", CONFIG_DIR / "calibration_libero.json"))
    data = json.loads(path.read_text())
    assert data["sample_count"] == 96
    model = owner.model
    owner.lowprecision = Native()
    model.backbone.half()
    model.action_head.vl_self_attention.half()
    model.action_head.vlln.half()
    model.backbone._reset_rotary_inv_freq()
    scales = data["activation_scales"]
    modules = dict(model.named_modules())
    shared = {}
    for name, module in list(modules.items()):
        if name.endswith(".self_attn.q_proj"):
            base = name[:-6]
            weights = [modules[base + k].weight for k in ["q_proj", "k_proj", "v_proj"]]
            g = torch.tensor(
                max(torch.cat(weights).float().abs().amax().item() / 448, 1e-12),
                device=weights[0].device,
                dtype=torch.float32,
            )
            for k in ["q_proj", "k_proj", "v_proj"]:
                shared[base + k] = g
    for name, scale in scales.items():
        if name.endswith(".lm_head"):
            continue
        module = modules[name]
        parent, key = name.rsplit(".", 1)
        setattr(modules[parent], key, FP8Linear(module, scale, owner.lowprecision, shared.get(name)))
    owner.qdit = QuantizedDiT(
        model.action_head.model,
        owner.lowprecision,
        {int(k): torch.tensor(v, device="cuda") for k, v in data["cross_globals"].items()},
    )
    assert model.action_head.model.attend_text_every_n_blocks == 2

    from engine.language.qkv import prepare as prepare_qkv_rope

    for layer in owner.l.layers:
        assert torch.equal(layer.mlp.gate_proj.activation_scale, layer.mlp.up_proj.activation_scale)
        prepare_qkv_rope(layer.self_attn)
    for component in [owner.a.state_encoder, owner.a.action_encoder, owner.a.action_decoder]:
        for param in component.parameters():
            param.data = param.detach().half().bfloat16()

    from engine.common.float_gemm import prepare

    prepare(model, owner.fixed["embodiment_id"])

    from engine.common.normalization import prepare as prepare_backbone

    prepare_backbone(owner)
