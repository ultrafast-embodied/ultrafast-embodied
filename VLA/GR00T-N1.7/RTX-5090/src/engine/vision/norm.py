from engine import LIB_DIR
import torch, ctypes as C


class Normalizer:
    def __init__(self, path, mode):
        self.lib = C.CDLL(str(path))
        self.run = self.lib.run_norm
        self.run.argtypes = [C.c_void_p] * 5 + [C.c_float, C.c_int, C.c_uint64]
        self.run.restype = C.c_int
        self.mode = mode

    def __getitem__(self, grid):
        def f(w, b, s, y, q, c, eps, **kwargs):
            assert c == 1024 and y.shape[-1] == c and y.numel() == 512 * c
            status = self.run(
                w.data_ptr(),
                b.data_ptr(),
                s.data_ptr(),
                y.data_ptr(),
                q.data_ptr(),
                eps,
                self.mode,
                torch.cuda.current_stream().cuda_stream,
            )
            if status:
                raise RuntimeError(status)

        return f

    def normalized(self, x, norm, scale):
        q = torch.empty((512, 1024), device=x.device, dtype=torch.float8_e4m3fn)
        self[(512,)](norm.weight, norm.bias, scale, x, q, 1024, norm.eps)
        return x, q


normalize = Normalizer(LIB_DIR.joinpath("kv_norm_native.so"), 1)
normalized = normalize.normalized
