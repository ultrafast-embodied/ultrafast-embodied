"""Bind the final kernels to the model before warmup and graph capture."""
import types
import weakref
import torch


def prepare(owner):
    from engine.vision.layer import vision
    from engine.vision.merger import merger
    from engine.language.layer import text
    from engine.language.weights import install as pack_text
    from engine.conditioning.layer import install as prepare_conditioning
    from engine.conditioning.tma import prepare_merger
    from engine.dit.encode import prepare as prepare_actions

    for i, layer in enumerate(owner.v.blocks):
        layer._next_vision = weakref.ref(owner.v.blocks[i + 1]) if i + 1 < len(owner.v.blocks) else None
        layer.forward = types.MethodType(vision, layer)
    for layer in owner.v.deepstack_merger_list:
        layer.forward = types.MethodType(merger, layer)
    for layer in owner.l.layers:
        layer.forward = types.MethodType(text, layer)

    a = owner.a.action_encoder
    t = torch.arange(4, device=owner.actions.device, dtype=torch.long) * 250
    owner._action_tau = a.pos_encoding(t[:, None]).reshape(4, -1).bfloat16().contiguous()
    owner._action_pos = owner.a.position_embedding(owner.posids).detach().contiguous()
    for b in owner.a.vl_self_attention.transformer_blocks:
        a = b.attn1
        assert all(torch.equal(a.to_q.activation_scale, p.activation_scale) for p in (a.to_k, a.to_v))
        assert a.norm_q is None and a.norm_k is None and b.pos_embed is None
        b._packed_qkv = torch.cat([a.to_q.q, a.to_k.q, a.to_v.q]).contiguous()
        b._packed_bias = torch.cat([a.to_q.bias, a.to_k.bias, a.to_v.bias]).contiguous()

    prepare_actions(owner)
    pack_text(owner)
    prepare_merger(owner)
    prepare_conditioning(owner)
