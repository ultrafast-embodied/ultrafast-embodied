"""Torch Q/K/V view-preserving BF16 FA2 test launches."""
from .paths import LIB
from ruainfer.models.ultrafast.graphs import ptr
import torch, ctypes as C


def load():
    return C.CDLL(str(LIB / "mfa23.so"))


def call(r, lib, q, k, v, algo):
    b, h, n, d = q.shape
    assert (b, h, n, d) == (1, 32, 752, 128)
    assert (b, h, n, d) in ((5, 16, 729, 72), (1, 32, 752, 128))
    assert k.shape == v.shape == ((5, 16, 729, 72) if d == 72 else (1, 8, 753, 128))
    for a in (q, k, v):
        assert (
            a.stride(-1) == 1
            and a.stride(1) == d
            and a.device.index == 6
            and a.dtype == torch.bfloat16
        )
        if b > 1:
            assert a.stride(0) == n * a.stride(2)
    y = q.new_empty((b, n + 1, h, d))
    lse = q.new_empty((b, h, n), dtype=torch.float32)
    r.check(
        lib.fa23(
            ptr(q),
            ptr(k),
            ptr(v),
            ptr(y),
            ptr(lse),
            int(d == 128),
            algo,
            q.stride(2),
            k.stride(2),
            v.stride(2),
            r.handle,
        )
    )
    return y
