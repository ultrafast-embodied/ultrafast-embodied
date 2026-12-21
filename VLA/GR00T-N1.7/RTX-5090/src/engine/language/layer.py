"""Full text Transformer layer with fixed recipe and padded token workspace."""
import ctypes as C

import torch

FIELDS = "x n1w n2w qn kn qw qas qws ow oas ows uw uas gws uws dw das dws cos sin xq raw q k v aq residual gu uq out deep map".split()


class Args(C.Structure):
    _fields_ = [(k, C.c_void_p) for k in FIELDS] + [
        ("m", C.c_int),
        ("eps", C.c_float),
        ("heps", C.c_float),
        ("timing", C.c_void_p),
        ("ready", C.c_void_p),
        ("epoch", C.c_uint),
    ]


def text(self, h, position_embeddings, **kw):
    m = h.shape[1]
    if m > 160:
        raise ValueError(f"KT Mega supports at most 160 tokens; received {m}")
    a = self.self_attn
    mlp = self.mlp
    if not hasattr(self, "_mega_buffers"):
        empty = lambda shape, dtype: torch.empty(shape, device=h.device, dtype=dtype)
        self._mega_buffers = dict(
            xq=empty((160, 2048), torch.uint8),
            raw=empty((160, 4096), torch.float16),
            q=empty((16, 160, 128), torch.bfloat16),
            k=empty((8, 160, 128), torch.bfloat16),
            v=empty((8, 160, 128), torch.bfloat16),
            aq=empty((160, 2048), torch.uint8),
            residual=empty((160, 2048), torch.float16),
            gu=empty((160, 12288), torch.float16),
            uq=empty((160, 6144), torch.uint8),
            out=empty(h.shape, torch.float16),
        )
        if not hasattr(self, "_mega_gu"):
            self._mega_gu = torch.cat([mlp.gate_proj.q, mlp.up_proj.q]).contiguous()
        self._mega_ready = torch.zeros(640, device=h.device, dtype=torch.int32)
        self._mega_timing = None
    t = dict(
        self._mega_buffers,
        x=h,
        n1w=self.input_layernorm.weight,
        n2w=self.post_attention_layernorm.weight,
        qn=a.q_norm.weight,
        kn=a.k_norm.weight,
        qw=a.packed_qkv_weight,
        qas=a.q_proj.activation_scale,
        qws=a.q_proj.scale,
        ow=a.o_proj.q,
        oas=a.o_proj.activation_scale,
        ows=a.o_proj.scale,
        uw=self._mega_gu,
        uas=mlp.gate_proj.activation_scale,
        gws=mlp.gate_proj.scale,
        uws=mlp.up_proj.scale,
        dw=mlp.down_proj.q,
        das=mlp.down_proj.activation_scale,
        dws=mlp.down_proj.scale,
        cos=position_embeddings[0],
        sin=position_embeddings[1],
        deep=kw.get("deepstack"),
        map=kw.get("token_map"),
    )
    if hasattr(self, "_kvm_h") and h.data_ptr() == self._kvm_h.data_ptr():
        t["n1w"] = None
        t["xq"] = self._kvm_xq
    args = Args(
        *[t[k].data_ptr() if t[k] is not None else None for k in FIELDS],
        m,
        self.input_layernorm.variance_epsilon,
        a.q_norm.variance_epsilon,
        self._mega_timing.data_ptr() if self._mega_timing is not None else None,
        self._mega_ready.data_ptr(),
        0,
    )
    err = self._stream_dispatch.run_text(args, torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"Text Mega launch {err}")
    return t["out"]
