from engine import LIB_DIR

import ctypes as C
import torch


class NativeQKV:
    def __init__(self):
        self.lib = C.CDLL(str(LIB_DIR.joinpath("qkv_native.so")))
        self.lib.run_qkv.argtypes = [C.c_void_p] * 10 + [C.c_uint64]
        self.lib.run_qkv.restype = C.c_int
        self.positions = {}

    def __getitem__(self, grid):
        def call(*args, **kw):
            tensors = list(args[:10])
            key = (tensors[5].data_ptr(), tensors[6].data_ptr())
            if key not in self.positions:
                self.positions[key] = (tensors[5].float(), tensors[6].float())
            tensors[5:7] = self.positions[key]
            status = self.lib.run_qkv(
                *(v.data_ptr() for v in tensors), torch.cuda.current_stream().cuda_stream
            )
            if status:
                raise RuntimeError(status)

        return call


qkv_rope = NativeQKV()
