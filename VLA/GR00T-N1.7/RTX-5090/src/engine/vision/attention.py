from engine import LIB_DIR

"""Two-view short ViT attention, FP16 MMA and FA2-compatible softmax rounding."""

import ctypes as C
import torch

lib = C.CDLL(str(LIB_DIR.joinpath("kv_attention_native.so")))
lib.run_attention.argtypes = [C.c_void_p] * 5 + [C.c_uint64]
lib.run_attention.restype = C.c_int


def run(q, k, v, scale):
    y = torch.empty((512, 1024), device=q.device, dtype=torch.float8_e4m3fn)
    err = lib.run_attention(
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        scale.data_ptr(),
        y.data_ptr(),
        torch.cuda.current_stream().cuda_stream,
    )
    if err:
        raise RuntimeError(err)
    return y
