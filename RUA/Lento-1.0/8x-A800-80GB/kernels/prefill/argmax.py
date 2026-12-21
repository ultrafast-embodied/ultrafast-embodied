from .paths import LIB
import torch, ctypes
from ruainfer.models.ultrafast.graphs import ptr


def load():
    return ctypes.CDLL(str(LIB / "mmax30.so"))


def top1(r, lib, x, mode):
    assert x.is_contiguous() and x.shape == (len(x), 151936) and len(x) in (1, 2, 8)
    assert x.device.index == 6 and x.dtype == torch.bfloat16 and x.data_ptr() % 16 == 0
    tmp = x.new_empty((len(x), 256), dtype=torch.int32)
    out = x.new_empty((len(x),), dtype=torch.long)
    r.check(lib.max30(ptr(x), ptr(tmp), ptr(out), len(x), mode, r.handle))
    return out
