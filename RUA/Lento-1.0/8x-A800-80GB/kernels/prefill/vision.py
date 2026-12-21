"""GPU6 Molmo2 Vision encoder opt-in replacements for imported sdpa models."""
from .paths import LIB
import torch
import torch.nn.functional as F
from types import SimpleNamespace as NS


class Block:
    def __init__(self, src, cfg):
        self.src = src
        self.cfg = cfg
        self.ops = {}
        self.trans = {}
        att = src.self_attn
        assert not att.training and att.num_key_value_groups == 1
        assert (
            att.config._attn_implementation == "sdpa"
        ), att.config._attn_implementation
        assert att.head_dim == 72, att.head_dim
        self.size = 0
        if cfg.get("qkv"):
            weights = [att.q_proj, att.k_proj, att.v_proj]
            self.w = torch.cat([l.weight for l in weights])
            self.b = (
                torch.cat([l.bias for l in weights])
                if att.q_proj.bias is not None
                else None
            )
            self.size = self.w.nbytes + (self.b.nbytes if self.b is not None else 0)

    def linear(self, name, x, w, b):
        if name in self.cfg.get("proj30", {}):
            from ruainfer.models.ultrafast.graphs import ptr

            n = 1152 if name == "o" else 3456
            assert x.shape == (5, 729, 1152) and x.is_contiguous()
            assert b.shape == (n,) and b.is_contiguous()
            y = x.new_empty(5, 729, n)
            algo = self.cfg["proj30"][name] + (100 if name == "o" else 0)
            self.rank20.check(
                self.api30.vqkv30(
                    ptr(x),
                    ptr(self.trans[name]),
                    ptr(y),
                    ptr(b),
                    None,
                    algo,
                    self.rank20.handle,
                )
            )
            return y
        if name not in self.ops:
            return F.linear(x, w, b)
        r, op = self.ops[name]
        m, n, k = op.shape
        a = x.view(-1, k)
        rows = len(a)
        assert rows == 3645 and rows <= m
        if rows < m:
            a = F.pad(a, (0, 0, 0, m - rows))
        return op(r, a, self.trans.get(name, w), b)[:rows].view(*x.shape[:-1], n)

    def __call__(self, x, mask):
        assert mask is None
        src = self.src
        att = src.self_attn
        if hasattr(self, "incoming"):
            z = self.incoming
            del self.incoming
        else:
            z = src.layer_norm1(x)
        if self.cfg.get("qkv"):
            qkv = self.linear("qkv", z, self.w, self.b)
            q, k, v = (
                y.view(*x.shape[:-1], -1, att.head_dim).transpose(1, 2)
                for y in qkv.chunk(3, -1)
            )
            if "fa27" in self.cfg:
                from . import vision_attention

                assert abs(att.scaling - 72 ** (-0.5)) < 1e-12
                y = vision_attention.call(
                    self.rank20, self.fa27, q, k, v, self.cfg["fa27"]
                ).reshape_as(x)
            else:
                y = (
                    F.scaled_dot_product_attention(q, k, v, scale=att.scaling)
                    .transpose(1, 2)
                    .reshape_as(x)
                    .contiguous()
                )
            y = self.linear("o", y, att.o_proj.weight, att.o_proj.bias)
        else:
            y, _ = att(z)
        if hasattr(self, "ln20"):
            h, z = self.ln20(self.rank20, src.layer_norm2, y, x)
        else:
            h = x + y
            z = src.layer_norm2(h)
        mlp = src.mlp
        if hasattr(self, "fc20"):
            z = self.fc20(self.rank20, z, self.weight20, mlp.fc1.bias)
        else:
            z = mlp.activation_fn(self.linear("fc1", z, mlp.fc1.weight, mlp.fc1.bias))
        z = self.linear("fc2", z, mlp.fc2.weight, mlp.fc2.bias)
        if hasattr(self, "after20"):
            out, norm = self.ln20(self.rank20, self.after20.src.layer_norm1, z, h)
            assert not hasattr(self.after20, "incoming")
            self.after20.incoming = norm
            return out
        return h + z


def configure(p, cfg):
    root = p.model
    m = root.model
    v = m.vision_tower
    layers = [
        Block(block, cfg)
        for block in v.layers[: max(m.config.adapter_config.vision_feature_layer) + 1]
    ]
    if cfg.get("fc20") is not None:
        from .vision_mlp import Gate

        assert "fc1" not in cfg.get("lt", {})
        op = Gate(layers[0].src.mlp.activation_fn, cfg["fc20"])
        p.packed_bytes += op.table.nbytes
        for f in layers:
            f.fc20 = op
            f.rank20 = p.ranks[0]
            f.weight20 = op.pack(f.src.mlp.fc1.weight)
            f.size += f.weight20.nbytes
    if "fa27" in cfg:
        from . import vision_attention

        assert cfg["qkv"]
        lib = vision_attention.load()
        for f in layers:
            f.fa27 = lib
            f.rank20 = p.ranks[0]
    if "ln20" in cfg:
        from .vision_norm import Norm

        norm = Norm(cfg["ln20"])
        for i, f in enumerate(layers):
            f.ln20 = norm
            f.rank20 = p.ranks[0]
            if i + 1 < len(layers):
                f.after20 = layers[i + 1]
    if cfg.get("proj30"):
        import ctypes, os

        api = ctypes.CDLL(os.path.join(LIB, "mvqkv30.so"))
        for f in layers:
            f.api30 = api
            f.rank20 = p.ranks[0]
            for name in cfg["proj30"]:
                assert name in ("qkv", "o") and name not in cfg.get("lt", {})
                w = f.w if name == "qkv" else f.src.self_attn.o_proj.weight
                n = w.shape[0]
                assert n in (1152, 3456)
                packed = (
                    F.pad(w, (0, 0, 0, -n % 256))
                    .view(-1, 4, 4, 2, 1152)
                    .transpose(1, 2)
                    .contiguous()
                )
                f.trans[name] = packed
                f.size += packed.nbytes
                if name == "qkv":
                    f.w = None
                    f.size -= w.nbytes
    if cfg.get("lt"):
        from .vltplan import VisionLt

        workspace = torch.empty(96 << 20, dtype=torch.uint8, device=6)
        for name, desc in cfg["lt"].items():
            rows, n, k, idx, info, limit = desc
            first = layers[0]
            bias = (
                first.b
                if name == "qkv"
                else first.src.self_attn.o_proj.bias
                if name == "o"
                else getattr(first.src.mlp, name).bias
            )
            impl = VisionLt
            op = impl(rows, n, k, workspace, bias, limit).use(idx, info)
            for layer in layers:
                layer.ops[name] = (p.ranks[0], op)
    p.packed_bytes += sum(layer.size for layer in layers)
    tower = NS(
        layers=layers,
        patch_embedding=v.patch_embedding,
        positional_embedding=v.positional_embedding,
    )
    p.model = NS(
        model=NS(
            config=m.config,
            vision_tower=tower,
            multi_modal_projector=m.multi_modal_projector,
        ),
        lm_head=root.lm_head,
    )
    if "crop20" in cfg or cfg.get("pool20"):
        from .image_patches import install

        install(p, cfg)
