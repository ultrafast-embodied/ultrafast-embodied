from engine import LIB_DIR

"""Specialized QKV and FFN Down for the four VL conditioning layers."""

import torch, ctypes as C, triton
from engine.common.split_gemm import split_finish


class Args(C.Structure):
    _fields_ = [(f, C.c_void_p) for f in "x w xs s0 s1 s2 bias table y k v".split()] + [("m", C.c_int)]


def pack(w, bn):
    n, k = w.shape
    t = w.view(torch.uint8).reshape(n // bn, bn, k // 64, 4, 16).permute(0, 2, 1, 3, 4)
    # 64B TMA XOR swizzle
    i = torch.arange(bn, device=w.device)
    j = torch.arange(4, device=w.device)
    return t[:, :, i[:, None], j[None, :] ^ ((i[:, None] >> 1) & 3), :].contiguous()


def load(name):
    lib = C.CDLL(str(LIB_DIR.joinpath(name + ".so")))
    lib.run_vl.argtypes = [Args, C.c_int, C.c_uint64]
    lib.run_vl.restype = C.c_int
    return lib


qkv = load("vl_qkv_tma")
down = load("vl_down_tma")


def launch(lib, kind, m, *fields):
    desc = Args(*[x.data_ptr() if x is not None else None for x in fields], m)
    err = lib.run_vl(desc, kind, torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(err)


def project(b, x, m):
    a = b.attn1
    q, k, v = [torch.empty((1, 32, m, 64), device=x.device, dtype=torch.float16) for _ in range(3)]
    launch(
        qkv,
        0,
        m,
        x,
        b._wqkv,
        a.to_q.activation_scale,
        a.to_q.scale,
        a.to_k.scale,
        a.to_v.scale,
        b._packed_bias,
        None,
        q,
        k,
        v,
    )
    return q, k, v


def partial(b, x, m):
    p = torch.empty((4, m, 2048), device=x.device, dtype=torch.float32)
    launch(down, 3, m, x, b._wdown, None, None, None, None, None, None, p, None, None)
    return p


def final(b, x, m, residual):
    lin = b.ff.net[2]
    p = partial(b, x, m)
    out = torch.empty_like(residual)
    split_finish[(triton.cdiv(m * 2048, 256),)](
        p,
        lin.activation_scale,
        lin.scale,
        lin.bias,
        out,
        residual,
        None,
        None,
        m,
        2048,
        4,
        True,
        True,
        True,
        256,
        True,
        False,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


def prepare(b):
    b._wqkv = pack(b._packed_qkv, 128)
    b._wdown = pack(b.ff.net[2].q, 256)


merger = load("merger_tma")


def prepare_merger(owner):
    for m in [owner.v.merger, *owner.v.deepstack_merger_list]:
        for l in [m.linear_fc1, m.linear_fc2]:
            l._packed_weight = pack(l.q, 64)


def merger_part(l, x, p):
    launch(
        merger,
        2 if l.q.size(0) == 4096 else 3,
        128,
        x,
        l._packed_weight,
        None,
        None,
        None,
        None,
        None,
        None,
        p,
        None,
        None,
    )
