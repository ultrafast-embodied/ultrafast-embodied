"""Runtime and calibration interface for Lt projection choices. Verify the full algorithm record."""
from .paths import LIB
import torch, ctypes as C
from ruainfer.models.ultrafast.graphs import ptr


class VisionLt:
    def __init__(self, m, n, k, tmp, bias, limit=96):
        self.shape = (m, n, k)
        self.tmp = tmp
        self.api = C.CDLL(str(LIB / "vlt10.so"))
        self.handle = C.c_void_p()
        self.limit = limit
        self.count = self.api.makeV10(
            C.byref(self.handle),
            m,
            n,
            k,
            tmp.numel(),
            limit,
            None if bias is None else ptr(bias),
        )
        if self.count < 0:
            raise RuntimeError(("makeV10", self.shape, self.count))

    def info(self, i):
        a = (C.c_int * 8)()
        rc = self.api.describeV10(self.handle, i, a)
        if rc:
            raise RuntimeError(("describeV10", self.shape, i, rc))
        return list(a)

    def use(self, i, info):
        if self.info(i) != info:
            i = next(j for j in range(self.count) if self.info(j) == info)
        self.index = i
        return self

    def call(self, r, i, x, w, y, bias):
        m, n, k = self.shape
        assert x.shape == (m, k) and w.shape == (n, k) and y.shape == (m, n)
        assert all(
            t.dtype == torch.bfloat16
            and t.is_contiguous()
            and t.device.index == r.device
            and t.data_ptr() % 16 == 0
            for t in (x, w, y)
        )
        return self.api.launchV10(
            self.handle,
            i,
            ptr(x),
            ptr(w),
            ptr(y),
            ptr(self.tmp),
            self.tmp.numel(),
            r.handle,
            None if bias is None else ptr(bias),
        )

    def __call__(self, r, x, w, bias):
        y = x.new_empty(self.shape[:2])
        rc = self.call(r, self.index, x, w, y, bias)
        if rc:
            raise RuntimeError(("launchV10", self.shape, self.index, rc))
        return y

    def close(self):
        if self.handle:
            self.api.closeV10(self.handle)
            self.handle = None

    def __del__(self):
        self.close()
