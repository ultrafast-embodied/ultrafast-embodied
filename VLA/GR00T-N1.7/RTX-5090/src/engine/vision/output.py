from engine import LIB_DIR
import torch, ctypes as C

from engine.vision.norm import normalized


def load_o(f):
    lib = C.CDLL(str(f))
    lib.run_o.argtypes = [C.c_void_p] * 7 + [C.c_uint64]
    lib.run_o.restype = C.c_int
    return lib


def project(self, x, h):
    lin = self.attn.proj
    if not hasattr(lin, "_o_tiled"):
        from engine.vision.ffn import tile_weight

        lin._o_tiled = tile_weight(lin.q)
    y = torch.empty_like(h)
    code = current.run_o(
        *[v.data_ptr() for v in (x, lin._o_tiled, lin.activation_scale, lin.scale, lin.bias, h, y)],
        torch.cuda.current_stream().cuda_stream
    )
    if code:
        raise RuntimeError(code)
    _, q = normalized(y, self.norm2, self.mlp.linear_fc1.activation_scale)
    return y, q


current = load_o(LIB_DIR.joinpath("kv_o_native.so"))
