from engine import LIB_DIR
import torch, ctypes as C

lib = C.CDLL(str(LIB_DIR.joinpath("vl_norm_native.so")))
lib.norm_q.argtypes = [C.c_void_p] * 7 + [C.c_int, C.c_float, C.c_uint64]
lib.norm_q.restype = C.c_int


def normalized(x, norm, scale, residual=None):
    c = x.shape[-1]
    m = x.numel() // c
    assert c == 2048
    y = torch.empty_like(x) if residual is not None else x
    q = torch.empty(((m + 15) // 16 * 16, c), device=x.device, dtype=torch.float8_e4m3fn)
    tensors = (x, residual, norm.weight, norm.bias, scale, q, y)
    err = lib.norm_q(
        *[v.data_ptr() if v is not None else None for v in tensors],
        m,
        norm.eps,
        torch.cuda.current_stream().cuda_stream,
    )
    if err:
        raise RuntimeError(f"Fused norm launch {err}")
    return y, q
