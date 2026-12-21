from engine import LIB_DIR
import ctypes as C

import torch


class Driver:
    def __init__(self):
        self.lib = C.CDLL(str(LIB_DIR.joinpath("native.so")))
        self.lib.error.restype = C.c_char_p
        self.lib.capture_count.argtypes = [C.c_uint64]
        for name, args in {
            "append_tail": [C.c_uint64] * 3 + [C.c_int],
            "instantiate": [C.c_uint64, C.c_uint64, C.POINTER(C.c_uint64), C.POINTER(C.c_int)],
            "launch": [C.c_uint64] * 2,
            "destroy": [C.c_uint64],
        }.items():
            getattr(self.lib, name).argtypes = args
        self.handles = torch.zeros(3, dtype=torch.int64, device="cuda")
        self.execs = []
        self.topology = []

    def check(self, r):
        if r:
            raise RuntimeError(self.lib.error().decode())

    def tail(self, step, kind):
        self.check(
            self.lib.append_tail(
                torch.cuda.current_stream().cuda_stream, step.data_ptr(), self.handles.data_ptr(), kind
            )
        )

    def build(self, graphs):
        for g in graphs:
            out = C.c_uint64()
            counts = (C.c_int * 4)()
            self.check(
                self.lib.instantiate(
                    g.raw_cuda_graph(), torch.cuda.current_stream().cuda_stream, C.byref(out), counts
                )
            )
            self.execs.append(out.value)
            self.topology.append(list(counts))
        self.handles.copy_(torch.tensor(self.execs, dtype=torch.int64))
        torch.cuda.synchronize()

    def launch(self):
        self.check(self.lib.launch(self.execs[0], torch.cuda.current_stream().cuda_stream))

    def close(self):
        for e in self.execs:
            self.check(self.lib.destroy(e))
        self.execs = []
