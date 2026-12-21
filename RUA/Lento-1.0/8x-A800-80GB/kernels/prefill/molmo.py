"""Molmo fixed-camera text and image execution. All weights stay BF16."""
from .paths import LIB
import copy
import torch
import torch.nn.functional as F
from types import MethodType
from ruainfer.models.ultrafast.grounder import Grounder
from ruainfer.models.ultrafast.fused import residual_norm, rotary_norm, swiglu
from ruainfer.models.ultrafast.molmo_attention import attend


def pack(g, c):
    plans = [
        c.get(phase, {}) for phase in ("image", "text", "decode", "d1", "d2", "d8")
    ]
    required = {cell.get("attention") for cell in plans}
    names = {k for k in ("qkv", "kv") if k in required}
    if any(cell.get("gu") and "mmagu" not in cell for cell in plans):
        names.add("gu")
    if any("mmagu" in cell for cell in plans):
        names.add("tile")
        assert c["fusion"] == 29
        from .gate_up import MMA

        packer = MMA()
    size = {"tile": 24576, "gu": 24576, "qkv": 6144, "kv": 2048}
    trans = set(c.get("transpose10", []))
    assert trans <= {"GU", "qkv"}
    for op in trans:
        cells = [
            cell
            for cell in plans
            if op in cell.get("nn", {}) or op in cell.get("lt", {})
        ]
        assert cells and all(op in cell.get("nn", {}) for cell in cells)
    extras = {op for cell in plans for op in cell.get("nn", {})} - trans
    assert extras <= {"q", "o", "D"}
    names.update(extras)
    size.update(q=4096, o=4096, D=12288)
    need = len(g.text.layers) * 4096 * 2 * sum(size[k] for k in names)
    if torch.cuda.mem_get_info(6)[0] < need + 11 * 1024**3:
        raise RuntimeError("would exceed deployment memory allowance")

    def joined(*modules):
        assert all(m.bias is None and m.weight.dtype == torch.bfloat16 for m in modules)
        return torch.cat([m.weight for m in modules], dim=0)

    packed = []
    for layer in g.text.layers:
        att = layer.self_attn
        mlp = layer.mlp
        w = {}
        for key in extras:
            mat = {"q": att.q_proj, "o": att.o_proj, "D": mlp.down_proj}[key]
            assert mat.bias is None
            w[key] = mat.weight.T.contiguous()
        if "qkv" in names:
            w["qkv"] = joined(att.q_proj, att.k_proj, att.v_proj)
        if "kv" in names:
            w["kv"] = joined(att.k_proj, att.v_proj)
        if "gu" in names:
            w["gu"] = joined(mlp.gate_proj, mlp.up_proj)
        if "tile" in names:
            flat = w.get("gu")
            if flat is None:
                flat = joined(mlp.gate_proj, mlp.up_proj)
            if c.get("stripe"):
                assert all(
                    cell["mmagu"] // 100 == c["stripe"]
                    for cell in plans
                    if "mmagu" in cell
                )
                w["tile"] = packer.pack(flat, c["stripe"])
            else:
                w["tile"] = packer.pack(flat)
            del flat
        for op in trans:
            key = op.lower()
            w[op] = w[key].T.contiguous()
            if op != key:
                del w[key]
        packed.append(w)
    return packed, need


def forward(self, x, pos, prefill, last=None):
    n = len(x)
    r = self.ranks[0]
    phase = "image" if prefill else "text" if last is not None else "d" + str(n)
    options = self.plan.get(
        phase, self.plan.get("decode", {}) if phase.startswith("d") else {}
    )
    if not options:
        return Grounder._forward(self, x, pos, prefill, last)
    assert (
        (phase == "image" and n == self.end)
        or (phase == "text" and n == self.length - self.end)
        or (n in (1, 2, 8) and phase[0] == "d")
    )
    rope = tuple(v.index_select(1, pos) for v in self.rope)
    rows = 800 if prefill else 544 if last is not None else n

    def pad(t, m):
        assert m >= n
        return F.pad(t, (0, 0, 0, m - n)) if m > n else t

    vec = self.vectors.get(phase)
    rms = vec.residual if vec else residual_norm
    activate = vec.activation if vec else swiglu
    rotary = vec.rotary if vec else rotary_norm
    need_clone = not (vec and vec.cfg.get("rot"))
    x, norm = rms(r, x, self.text.layers[0].input_layernorm.weight)
    algos = self.algos.get(phase, {})

    def dot(op, z, w):
        if op in options.get("nn", {}):
            return algos[op](r, z, weights[op])
        if op in algos:
            return algos[op](r, z, w)
        return F.linear(z, w)

    for idx, layer in enumerate(self.text.layers):
        weights = self.weights[idx]
        att = layer.self_attn
        cache = self.kv[idx]
        mode = options.get("attention")
        kv_in = pad(norm, options.get("kv_m", rows))
        if mode == "qkv":
            q, k, v = dot("qkv", kv_in, weights["qkv"])[:n].split(
                (4096, 1024, 1024), -1
            )
            if need_clone:
                q = q.clone(memory_format=torch.contiguous_format)
            if need_clone:
                k = k.clone(memory_format=torch.contiguous_format)
            if need_clone:
                v = v.clone(memory_format=torch.contiguous_format)
        elif mode == "kv":
            fork = options.get("fork20", 0)
            if fork:
                assert not need_clone and mode == "kv" and phase in ("d1", "d2", "d8")
                aux = r.qkv_stream20
                assert aux.cuda_stream != r.stream.cuda_stream
                aux.wait_stream(r.stream)
                if fork == 2:
                    with torch.cuda.stream(aux):
                        q = F.linear(norm, att.q_proj.weight)
                    kv = dot("kv", kv_in, weights["kv"])
                else:
                    assert fork == 3
                    with torch.cuda.stream(aux):
                        kv = algos["kv"](r.qkv_rank20, kv_in, weights["kv"])
                    q = F.linear(norm, att.q_proj.weight)
                r.stream.wait_stream(aux)
                k, v = kv.chunk(2, dim=-1)
            else:
                q = dot("q", norm, att.q_proj.weight)
                k, v = dot("kv", kv_in, weights["kv"])[:n].chunk(2, dim=-1)
            if need_clone:
                k = k.clone(memory_format=torch.contiguous_format)
            if need_clone:
                v = v.clone(memory_format=torch.contiguous_format)
        else:
            q = dot("q", norm, att.q_proj.weight)
            k = att.k_proj(kv_in)[:n]
            v = att.v_proj(kv_in)[:n]
        store = {}
        if prefill and options.get("vec", {}).get("dual"):
            assert vec and vec.cfg.get("rot")
            store["shadow"] = self.dual_slot[idx]
        q, k = rotary(
            r,
            q,
            k,
            att.q_norm.weight,
            att.k_norm.weight,
            rope,
            cache=cache,
            value=v.as_strided((n, 8, 128), (v.stride(0), 128, 1)),
            slots=None if prefill else pos,
            **store
        )
        k, v = cache[:, : n if prefill else self.context].unbind()
        if prefill and "fa23" in options:
            from . import image_attention

            assert n == 753
            y = image_attention.call(
                r,
                self.lib23,
                q[:, :, 1:n],
                k.transpose(0, 1)[None],
                v.transpose(0, 1)[None],
                options["fa23"],
            )[0]
        elif prefill:
            bos = v[:1].repeat_interleave(4, dim=1)
            image = F.scaled_dot_product_attention(
                q[:, :, 1:n],
                k.transpose(0, 1)[None],
                v.transpose(0, 1)[None],
                enable_gqa=True,
            )[0].transpose(0, 1)
            y = torch.cat((bos, image), dim=0)
        elif "ta25" in options:
            assert phase == "text" and self.end == 753 and n == 231
            from . import text_attention

            y = text_attention.attend(
                r, self.ta25, q[0].transpose(0, 1), k, v, options["ta25"]
            )
        elif options.get("att"):
            assert (
                len(options["att"]) == 5
                and options["att"][3] == 64
                and phase in ("d1", "d2", "d8")
            )
            from . import decode_attention as driver

            y = driver.attend(q[0].transpose(0, 1), k, v, pos, options["att"])
        else:
            y = attend(q[0].transpose(0, 1), k, v, pos)
        out = dot("o", y.view(n, -1), att.o_proj.weight)
        if options.get("packx"):
            from ruainfer.models.ultrafast.graphs import ptr

            w = layer.post_attention_layernorm.weight
            assert out.shape == x.shape == (n, 4096) and n in (1, 8)
            assert all(
                t.is_contiguous() and t.dtype == torch.bfloat16 for t in [out, w, x]
            )
            z, norm = torch.empty_like(out), torch.empty_like(out)
            r.check(
                vec.packed(
                    ptr(out),
                    ptr(x),
                    ptr(w),
                    ptr(z),
                    ptr(norm),
                    n,
                    vec.cfg.get("small") or vec.cfg["ordered"],
                    r.handle,
                )
            )
            x = z
        else:
            x, norm = rms(r, out, layer.post_attention_layernorm.weight, x)
        mlp = layer.mlp
        if "gu32" in options:
            from ruainfer.models.ultrafast.graphs import ptr

            assert (
                n in (753, 231)
                and norm.is_contiguous()
                and weights["GU"].shape == (4096, 24576)
            )
            hidden = norm.new_empty(n, 12288)
            r.check(
                self.lib32.mgu32(
                    ptr(norm),
                    ptr(weights["GU"]),
                    ptr(hidden),
                    n,
                    options["gu32"],
                    ptr(self.lut32),
                    r.handle,
                )
            )
        elif options.get("mmagu") is not None and self.plan.get("fusion"):
            hidden = (self.packed_gu if options.get("packx") else self.mmagu)(
                r, norm, weights["tile"], options["mmagu"]
            )
        else:
            if options.get("mmagu") is not None:
                gate, up = self.mmagu(r, norm, weights["tile"], options["mmagu"]).chunk(
                    2, -1
                )
            elif options.get("gu"):
                gate, up = dot("GU", norm, weights.get("gu")).chunk(2, -1)
            else:
                gate, up = mlp.gate_proj(norm), mlp.up_proj(norm)
            hidden = activate(r, gate, up)
        source = pad(hidden, options.get("down_m", rows))
        down = (
            dot("D", source, mlp.down_proj.weight)[:n]
            if "D" in algos
            else mlp.down_proj(source)[:n]
        )
        if idx + 1 < len(self.text.layers):
            x, norm = rms(r, down, self.text.layers[idx + 1].input_layernorm.weight, x)
        else:
            x = x + down
    if prefill:
        return None
    if last is not None:
        x = x.index_select(0, last - 1)
    if self.plan.get("best30"):
        from . import argmax

        logits = self.model.lm_head(self.text.norm(x))
        return argmax.top1(r, self.max30, logits, int(len(x) == 8))
    return self.model.lm_head(self.text.norm(x)).argmax(-1)


def configure(g, c, pack_layers):
    clone = copy.copy(g)
    clone.plan = c
    if c.get("best30"):
        from . import argmax

        clone.max30 = argmax.load()
    if "ta25" in c.get("text", {}):
        from . import text_attention

        clone.ta25 = text_attention.load()
    if any("gu32" in c.get(k, {}) for k in ("image", "text")):
        import ctypes, os
        from ruainfer.models.ultrafast.graphs import ptr

        clone.lib32 = ctypes.CDLL(os.path.join(LIB, "mgu32.so"))
        clone.lut32 = torch.empty(65536, device=6, dtype=torch.bfloat16)
        rank = g.ranks[0]
        rank.check(clone.lib32.silu32(ptr(clone.lut32), rank.handle))
    if "fa23" in c.get("image", {}):
        from . import image_attention

        clone.lib23 = image_attention.load()
    clone.weights, clone.packed_bytes = pack_layers(g, c)
    if any(isinstance(v, dict) and "mmagu" in v for v in c.values()):
        assert c["fusion"] == 29
        from .gate_up import MMA

        clone.mmagu = MMA()
        if any(isinstance(v, dict) and v.get("packx") for v in c.values()):
            assert c["fusion"] == 29 and c["stripe"] == 128
            from .packed_gate_up import MMA as P

            clone.packed_gu = P()
    if hasattr(clone, "lut32"):
        clone.packed_bytes += clone.lut32.nbytes
    clone.vectors = {}
    for phase, opts in c.items():
        if isinstance(opts, dict) and opts.get("vec"):
            from .elementwise import Vec

            vec = clone.vectors[phase] = Vec(opts["vec"])
            if opts.get("packx"):
                assert phase in ("d1", "d8")
                import ctypes, os

                so = "norm30" if phase == "d1" else "norm31"
                vec.packed = getattr(ctypes.CDLL(os.path.join(LIB, so + ".so")), so)
    clone.algos = {}
    if any(isinstance(v, dict) and v.get("lt") for v in c.values()):
        from .ltplan import Lt

        workspace = torch.empty(96 << 20, dtype=torch.uint8, device=6)
        for phase, opts in c.items():
            if not isinstance(opts, dict) or not opts.get("lt"):
                continue
            clone.algos[phase] = {}
            for key, desc in opts["lt"].items():
                m, n, k, i, info, limit, *seed = desc
                if seed:
                    from .kltplan import LtSweep

                    op = LtSweep(m, n, k, workspace, limit, seed[0], False)
                else:
                    op = Lt(m, n, k, workspace, limit)
                clone.algos[phase][key] = op.use(i, info)
    for phase, opts in c.items():
        if not isinstance(opts, dict) or not opts.get("nn"):
            continue
        from .nltplan import LtNN

        if "workspace" not in locals():
            workspace = torch.empty(96 << 20, dtype=torch.uint8, device=6)
        methods = clone.algos.setdefault(phase, {})
        for key, desc in opts["nn"].items():
            m, n, k, i, info, limit, *seed = desc
            if seed:
                from .sltplan import LtSweep

                op = LtSweep(m, n, k, workspace, limit, seed[0], True)
            else:
                op = LtNN(m, n, k, workspace, limit)
            methods[key] = op.use(i, info)
    clone._forward = MethodType(forward, clone)
    if c.get("vision"):
        from . import vision

        vision.configure(clone, c["vision"])
    return clone
