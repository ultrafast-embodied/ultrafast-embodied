from .paths import LIB
import torch, ctypes
from ruainfer.models.ultrafast.graphs import ptr


def load():
    return ctypes.CDLL(str(LIB / "matt25.so"))


def attend(r, lib, q, k, v, code):
    assert q.shape == (231, 32, 128) and k.shape == v.shape == (1024, 8, 128)
    assert all(
        t.dtype == torch.bfloat16
        and t.is_contiguous()
        and t.device.index == 6
        and t.data_ptr() % 16 == 0
        for t in (q, k, v)
    )
    y = torch.empty_like(q)
    r.check(lib.matt25(ptr(q), ptr(k), ptr(v), ptr(y), code, r.handle))
    return y
