from .paths import LIB
import torch, ctypes
from ruainfer.models.ultrafast.graphs import ptr


class Gate:
    def __init__(self, activation, code):
        self.lib = ctypes.CDLL(str(LIB / "mvfc20.so"))
        self.code = code
        v = (
            torch.arange(65536, device=6, dtype=torch.int32)
            .to(torch.int16)
            .view(torch.bfloat16)
        )
        self.table = activation(v)
        assert self.table.dtype == v.dtype and self.table.is_contiguous()

    def pack(self, w):
        assert w.shape == (4304, 1152) and w.is_contiguous()
        return (
            torch.nn.functional.pad(w, (0, 0, 0, 48))
            .view(136, 4, 4, 2, 1152)
            .transpose(1, 2)
            .contiguous()
        )

    def __call__(self, r, x, w, b, code=None):
        if code is None:
            code = self.code
        assert x.shape == (5, 729, 1152) and b.shape == (4304,)
        assert all(
            t.dtype == torch.bfloat16 and t.device.index == 6 and t.is_contiguous()
            for t in (x, w, b)
        )
        y = x.new_empty(5, 729, 4304)
        r.check(
            self.lib.vfc20(
                ptr(x), ptr(w), ptr(y), ptr(b), ptr(self.table), code, r.handle
            )
        )
        return y
