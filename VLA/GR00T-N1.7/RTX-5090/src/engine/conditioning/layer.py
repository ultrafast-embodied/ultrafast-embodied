from engine import LIB_DIR
import engine.conditioning.tma as vlfast

import ctypes as C, types, weakref
import torch, triton


from engine.conditioning.gelu import vl_up_gelu as up_gelu
from engine.conditioning.norm import normalized
from engine.common.split_gemm import split_main


lib = C.CDLL(str(LIB_DIR.joinpath("vl_boundary_native.so")))
lib.run_finish_norm.argtypes = [C.c_void_p] * 10 + [C.c_int, C.c_float, C.c_uint64]
lib.run_finish_norm.restype = C.c_int

attention_lib = C.CDLL(str(LIB_DIR.joinpath("vl_attention_native.so")))
attention_lib.run_attention.argtypes = [C.c_void_p] * 5 + [C.c_int, C.c_uint64]
attention_lib.run_attention.restype = C.c_int


def finish_project(lin, x, h, norm, scale, downblock=None):
    m = h.shape[1]
    n, k = lin.q.shape
    if downblock is not None:
        p = vlfast.partial(downblock, x, m)
    else:
        p = torch.empty((4, m, n), device=x.device, dtype=torch.float32)
        split_main[(triton.cdiv(m, 32), triton.cdiv(n, 128), 4)](
            x,
            lin.q,
            p,
            m,
            n,
            k,
            *lin.q.stride(),
            True,
            4,
            32,
            128,
            128,
            num_warps=4,
            num_stages=3,
            enable_fp_fusion=False
        )
    y = torch.empty_like(h)
    q = torch.empty((triton.cdiv(m, 16) * 16, n), device=x.device, dtype=torch.float8_e4m3fn)
    inputs = (p, lin.activation_scale, lin.scale, lin.bias, h, norm.weight, norm.bias, scale, q, y)
    error = lib.run_finish_norm(
        *[v.data_ptr() for v in inputs], m, norm.eps, torch.cuda.current_stream().cuda_stream
    )
    if error:
        raise RuntimeError(error)
    return y, q


def block(self, h, **kw):
    att = self.attn1
    up = self.ff.net[0].proj
    down = self.ff.net[2]
    m = h.shape[1]
    c = h.shape[-1]
    pm = triton.cdiv(m, 16) * 16
    if hasattr(self, "_incoming_h") and h.data_ptr() == self._incoming_h.data_ptr():
        x = self._incoming_q
    else:
        _, x = normalized(h, self.norm1, att.to_q.activation_scale)
    q, k, v = vlfast.project(self, x, m)

    lin = att.to_out[0]
    aq = torch.empty((pm, c), device=h.device, dtype=torch.float8_e4m3fn)
    status = attention_lib.run_attention(
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        lin.activation_scale.data_ptr(),
        aq.data_ptr(),
        m,
        torch.cuda.current_stream().cuda_stream,
    )
    if status:
        raise RuntimeError(status)
    residual, x = finish_project(lin, aq, h, self.norm3, up.activation_scale)
    aq = torch.empty((pm, up.q.shape[0]), device=h.device, dtype=torch.float8_e4m3fn)
    n = up.q.shape[0]
    up_gelu[(triton.cdiv(m, 32), triton.cdiv(n, 128))](
        x,
        up.q,
        up.activation_scale,
        up.scale,
        up.bias,
        down.activation_scale,
        aq,
        m,
        n,
        c,
        self.ff.net[0].approximate == "tanh",
        32,
        128,
        128,
        num_warps=8,
        num_stages=3,
        enable_fp_fusion=False,
    )
    following = self._following() if self._following else None
    if following is not None:
        y, q = finish_project(
            down, aq, residual, following.norm1, following.attn1.to_q.activation_scale, self
        )
        following._incoming_h = y
        following._incoming_q = q
        return y
    return vlfast.final(self, aq, m, residual)


def install(owner):
    layers = owner.a.vl_self_attention.transformer_blocks
    for i, b in enumerate(layers):
        vlfast.prepare(b)
        b._following = weakref.ref(layers[i + 1]) if i + 1 < len(layers) else None
        b.forward = types.MethodType(block, b)
