"""Residual plus full LayerNorm for the fixed BF16 image encoder."""
from .paths import LIB
from ruainfer.models.ultrafast.graphs import ptr
import ctypes as C, torch


class Norm:
    def __init__(self, code):
        self.lib = C.CDLL(str(LIB / "mvnorm22.so"))
        self.code = code

    def __call__(self, r, layer, x, skip=None):
        assert x.shape == (5, 729, 1152) and layer.eps == 1.0e-6
        w, b = layer.weight, layer.bias
        h = x if skip is None else torch.empty_like(x)
        out = torch.empty_like(x)
        if skip is not None:
            assert skip.shape == x.shape
        assert all(
            t.is_contiguous() and t.device.index == 6 and t.dtype == torch.bfloat16
            for t in (x, skip, w, b)
            if t is not None
        )
        r.check(
            self.lib.vision20(
                ptr(x),
                ptr(skip) if skip is not None else None,
                ptr(w),
                ptr(b),
                ptr(h),
                ptr(out),
                self.code,
                r.handle,
            )
        )
        return h, out
