from .paths import LIB
import torch, ctypes
from ruainfer.models.ultrafast.graphs import ptr


class MMA:
    def __init__(self):
        self.api = ctypes.CDLL(str(LIB / "mma30.so"))

    def pack(self, w, stripe=1):
        n, k = w.shape
        assert (
            n % 32 == 0
            and k % 1024 == 0
            and w.dtype == torch.bfloat16
            and w.is_contiguous()
        )
        assert (
            stripe in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
            and (n // 8) % stripe == 0
        )
        return (
            w.view(2, n // 8 // stripe, stripe, 4, k // 32, 4, 4, 2)
            .permute(1, 4, 2, 3, 0, 6, 5, 7)
            .contiguous()
            .view_as(w)
        )

    def __call__(self, r, x, w, algo):
        m, k = x.shape
        n = w.size(0)
        assert x.is_contiguous() and w.is_contiguous() and w.size(1) == k
        assert x.dtype == w.dtype == torch.bfloat16 and m in [1, 2, 8]
        assert x.device.index == w.device.index == r.device
        assert algo // 100 in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
        y = x.new_empty((m, n // 2))
        r.check(self.api.mm30(ptr(x), ptr(w), ptr(y), m, n, k, algo, r.handle))
        return y
