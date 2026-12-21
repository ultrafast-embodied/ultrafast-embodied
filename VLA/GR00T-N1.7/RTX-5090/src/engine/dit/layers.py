"""Full DiT recipe blocks; scheduling remains in Runtime."""
from engine.common.float_gemm import linear
import torch
import torch.nn.functional as F
from engine.common.projections import FP4Linear, qdq_weight


class QuantizedDiT:
    from engine.dit.attention import attention
    from engine.dit.ffn import feedforward

    def __init__(self, model, backend, cross_globals):
        self.model = model
        self.backend = backend
        self.cross_globals = cross_globals
        self.layers = []
        self.attention_indices = {}
        groups = {0: [], 2: []}
        for j, b in enumerate(model.transformer_blocks):
            if j % 2 == 0:
                groups[j % 4].extend([b.attn1.to_k.weight, b.attn1.to_v.weight])
        globals = {
            g: torch.tensor(
                max(torch.cat(ws).float().abs().amax().item() / 2688, 1e-12),
                device=ws[0].device,
                dtype=torch.float32,
            )
            for g, ws in groups.items()
        }
        for j, b in enumerate(model.transformer_blocks):
            a = b.attn1
            d = {"source": b, "modulation": qdq_weight(b.norm1.linear, True)}
            if j % 2:
                d["qkv"] = FP4Linear(
                    torch.cat([a.to_q.weight, a.to_k.weight, a.to_v.weight]),
                    None if a.to_q.bias is None else torch.cat([a.to_q.bias, a.to_k.bias, a.to_v.bias]),
                    backend,
                )
            else:
                d["q"] = FP4Linear(a.to_q.weight, a.to_q.bias, backend)
                for name in ["k", "v"]:
                    lin = getattr(a, "to_" + name)
                    d[name] = FP4Linear(lin.weight, lin.bias, backend, globals[j % 4])
            for name, lin in [("o", a.to_out[0]), ("up", b.ff.net[0].proj), ("down", b.ff.net[2])]:
                d[name] = FP4Linear(lin.weight, lin.bias, backend)
            self.layers.append(d)
        self.time = [
            qdq_weight(model.timestep_encoder.timestep_embedder.linear_1),
            qdq_weight(model.timestep_encoder.timestep_embedder.linear_2),
        ]
        self.output_mod = qdq_weight(model.proj_out_1)
        self.output = qdq_weight(model.proj_out_2, True)
        times = []
        mods = []
        for step in range(4):
            t = torch.tensor([step * 250], device=self.time[0][0].device, dtype=torch.long)
            temb = self._timestep(t)
            times.append(temb)
            current = []
            for d in self.layers:
                w, b = d["modulation"]
                current.append(
                    linear(F.silu(temb.float()), w.float(), None if b is None else b.float()).bfloat16()
                )
            current.append(linear(F.silu(temb.float()), *self.output_mod).bfloat16())
            mods.append(torch.stack(current))
        self.unit_scale = torch.ones((), device=times[0].device, dtype=torch.float32)
        self.time_table = torch.cat(times)
        self.modulation_table = torch.stack(mods)
        from engine.dit.packing import prepare

        for layer in self.layers:
            prepare(layer["up"])
            prepare(layer["down"])
        from engine.conditioning.weights import prepare as prepare_cross

        self.cross_packed = prepare_cross(self)
        from engine.dit.packing import prepare_cross as prepare_attention_o

        for j, layer in enumerate(self.layers):
            if j % 2 == 0:
                prepare_attention_o(layer["q"], layer["o"])

    def prepare_kv(self, vl):
        from engine.conditioning.cross_kv import project

        self.kv = project(self, vl, self.cross_packed)

    def _timestep(self, t):
        x = self.model.timestep_encoder.time_proj(t).float()
        x = F.silu(linear(x, *self.time[0]))
        return linear(x, *self.time[1]).bfloat16()
