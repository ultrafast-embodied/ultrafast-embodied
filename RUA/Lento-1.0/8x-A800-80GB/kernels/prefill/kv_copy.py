"""Fixed pitched prefix copies. No policy or allocation changes."""
from .paths import LIB
import ctypes as C, torch
from ruainfer.models.ultrafast.graphs import ptr


class Move:
    def __init__(self):
        self.lib = C.CDLL(str(LIB / "dual10.so"))

    def __call__(self, r, dst, src, opt):
        assert dst.shape == src.shape == (36, 2, 753, 8, 128)
        for t in (src, dst):
            assert (
                t.dtype == torch.bfloat16
                and t.device.index == 6
                and t.stride()[2:] == (1024, 128, 1)
            )
            assert (
                t.stride(0) == 2 * t.stride(1)
                and t.stride(1) % 8 == 0
                and t.data_ptr() % 16 == 0
            )
        r.check(
            self.lib.move10(
                ptr(dst), ptr(src), dst.stride(1), src.stride(1), opt, r.handle
            )
        )
