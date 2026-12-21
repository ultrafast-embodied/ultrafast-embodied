from engine import LIB_DIR

"""Request-local Cross-K/V projection directly into the final head layout."""
import ctypes as C

import torch
from engine.conditioning.gather import selected_layout

lib = None


def load(path):
    global lib
    lib = C.CDLL(str(path))
    lib.fp4_cross.argtypes = [C.c_void_p] * 9 + [C.c_int] * 6 + [C.c_uint64]
    lib.fp4_cross.restype = C.c_int


def project(qdit, vl, groups):
    vl = vl.bfloat16()
    result = {}
    for group, packed in groups.items():
        indices = qdit.attention_indices[group]
        count = indices.numel()
        bn = 32 if count <= 32 else 128
        q, s, g = selected_layout(vl[0], indices, qdit.cross_globals[group])
        m = q.shape[0]
        n = packed["q"].shape[0]
        k = q.shape[1] * 2
        w, ws = qdit.backend.packed_weight(packed["q"], packed["scales"], n, k)
        splits = 4 if m <= 64 else 1
        partial = torch.empty(
            (splits, m, n) if splits > 1 else (1,), device=vl.device, dtype=torch.float32
        )
        out = torch.empty((len(packed["names"]), 32, bn, 48), device=vl.device, dtype=torch.bfloat16)
        tensors = [q, w, s, ws, partial, out, g, packed["global_scale"], packed["bias"]]
        status = lib.fp4_cross(
            *[x.data_ptr() if x is not None else None for x in tensors],
            m,
            n,
            k,
            splits,
            count,
            bn,
            torch.cuda.current_stream().cuda_stream
        )
        if status:
            raise RuntimeError(status)
        for i, (j, name) in enumerate(packed["names"]):
            if j not in result:
                result[j] = [None, None]
            result[j][0 if name == "k" else 1] = out[i : i + 1]
    return {j: tuple(kv) for j, kv in result.items()}


load(LIB_DIR.joinpath("cross_fused_native.so"))
