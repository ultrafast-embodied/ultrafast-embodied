from .paths import LIB
import ctypes, torch
from ruainfer.models.ultrafast.graphs import ptr
from ruainfer.models.ultrafast.fused import residual_norm, rotary_norm, swiglu


class Vec:
    def __init__(self, flags):
        self.lib = ctypes.CDLL(str(LIB / "vec10.so"))
        self.cfg = flags
        if flags.get("glu24"):
            self.g24 = ctypes.CDLL(str(LIB / "glu24.so"))
        if flags.get("small"):
            self.small = ctypes.CDLL(str(LIB / "norm23.so"))
        if flags.get("ordered"):
            self.norm20 = ctypes.CDLL(str(LIB / "norm22.so"))
        if flags.get("dual"):
            self.dual = ctypes.CDLL(str(LIB / "dual10.so"))

    def residual(self, r, x, w, skip=None):
        if not self.cfg.get("ordered") and not self.cfg.get("norm"):
            return residual_norm(r, x, w, skip)
        assert (
            x.is_contiguous() and x.shape[1] == w.numel() == 4096 and w.is_contiguous()
        )
        assert w.dtype == x.dtype == torch.bfloat16
        if skip is not None:
            assert skip.is_contiguous() and skip.shape == x.shape
        z = x if skip is None else torch.empty_like(x)
        y = torch.empty_like(x)
        args = [
            ptr(x),
            None if skip is None else ptr(skip),
            ptr(w),
            ptr(z),
            ptr(y),
            len(x),
        ]
        if self.cfg.get("small"):
            r.check(self.small.norm23(*args, self.cfg["small"], r.handle))
        elif self.cfg.get("ordered"):
            r.check(self.norm20.norm20(*args, self.cfg["ordered"], r.handle))
        else:
            r.check(self.lib.norm10(*args, r.handle))
        return z, y

    def rotary(self, r, q, k, qw, kw, rope, *, cache, value, slots, shadow=None):
        if not self.cfg.get("rot"):
            return rotary_norm(
                r, q, k, qw, kw, rope, cache=cache, value=value, slots=slots
            )
        n = len(q)
        key, val = cache.unbind()
        assert (
            q.shape == (n, 4096) and k.shape == (n, 1024) and value.shape == (n, 8, 128)
        )
        assert k.stride(0) == value.stride(0) and q.stride(1) == k.stride(1) == 1
        assert all(
            t.dtype == torch.bfloat16 and t.device == q.device
            for t in (k, q, qw, kw, value, cache, *rope)
        )
        assert all(t.is_contiguous() for t in (key, val, qw, kw, *rope))
        assert qw.numel() == kw.numel() == 128 and all(
            t.numel() == n * 128 for t in rope
        )
        assert slots is None or (
            slots.is_contiguous() and slots.dtype == torch.long and slots.numel() == n
        )
        out = q.new_empty((n, 32, 128))
        args = [
            *map(ptr, (q, k, value, qw, kw, *rope, out, key, val)),
            None if slots is None else ptr(slots),
            n,
            q.stride(0),
            k.stride(0),
            self.cfg["rot"],
        ]
        if shadow is not None:
            assert (
                slots is None
                and shadow.is_contiguous()
                and shadow.shape == (2, n, 8, 128)
                and shadow.dtype == q.dtype
                and shadow.device == q.device
            )
            r.check(self.dual.rotdup10(*args, *map(ptr, shadow.unbind()), r.handle))
        else:
            r.check(self.lib.rot10(*args, r.handle))
        return out.transpose(0, 1)[None], key

    def activation(self, r, g, u):
        if not self.cfg.get("glu"):
            return swiglu(r, g, u)
        assert (
            g.shape == u.shape
            and g.shape[1] == 12288
            and g.stride() == u.stride()
            and g.stride(1) == 1
        )
        assert g.dtype == u.dtype == torch.bfloat16
        y = g.new_empty(g.shape)
        if self.cfg.get("glu24"):
            r.check(
                self.g24.glu24(
                    ptr(g),
                    ptr(u),
                    ptr(y),
                    len(g),
                    g.stride(0),
                    self.cfg["glu24"],
                    r.handle,
                )
            )
        else:
            r.check(
                self.lib.glu10(
                    ptr(g),
                    ptr(u),
                    ptr(y),
                    len(g),
                    g.stride(0),
                    self.cfg["glu"],
                    r.handle,
                )
            )
        return y
