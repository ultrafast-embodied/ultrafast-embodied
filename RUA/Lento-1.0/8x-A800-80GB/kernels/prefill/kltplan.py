"""Runtime and calibration interface for Lt projection choices. Verify the full algorithm record."""
from .paths import LIB
import torch, ctypes as C
from ruainfer.models.ultrafast.graphs import ptr


class LtSweep:
    def __init__(self, m, n, k, tmp, limit, seed, trans):
        self.trans = trans
        self.shape = (m, n, k)
        self.tmp = tmp
        self.api = C.CDLL(str(LIB / "klt10.so"))
        self.handle = C.c_void_p()
        self.limit = limit
        self.count = self.api.make10(
            C.byref(self.handle), m, n, k, tmp.numel(), limit, seed, int(trans)
        )
        if self.count < 0:
            raise RuntimeError(("make10", self.shape, self.count))

    def info(self, i):
        a = (C.c_int * 8)()
        rc = self.api.describe10(self.handle, i, a)
        if rc:
            raise RuntimeError(("describe10", self.shape, i, rc))
        return list(a)

    def use(self, i, info):
        if self.info(i) != info:
            i = next(j for j in range(self.count) if self.info(j) == info)
        self.index = i
        return self

    def call(self, r, i, x, w, y):
        m, n, k = self.shape
        assert (
            x.shape == (m, k)
            and w.shape == ((k, n) if self.trans else (n, k))
            and y.shape == (m, n)
        )
        assert all(
            t.dtype == torch.bfloat16
            and t.is_contiguous()
            and t.device.index == r.device
            and t.data_ptr() % 16 == 0
            for t in (x, w, y)
        )
        return self.api.launch10(
            self.handle,
            i,
            ptr(x),
            ptr(w),
            ptr(y),
            ptr(self.tmp),
            self.tmp.numel(),
            r.handle,
        )

    def __call__(self, r, x, w):
        y = x.new_empty(self.shape[:2])
        rc = self.call(r, self.index, x, w, y)
        if rc:
            raise RuntimeError(("launch10", self.shape, self.index, rc))
        return y

    def close(self):
        if self.handle:
            self.api.close10(self.handle)
            self.handle = None

    def __del__(self):
        self.close()
