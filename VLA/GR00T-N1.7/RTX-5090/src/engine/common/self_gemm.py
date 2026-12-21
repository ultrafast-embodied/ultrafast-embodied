from engine import LIB_DIR

"""SM120 GEMMs. No BLAS calls; FP8 MMA accumulates in FP32."""
import ctypes

import torch
import triton
import triton.language as tl


@triton.jit
def fp8_gemm(
    X,
    W,
    XS,
    WS,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    BIAS: tl.constexpr = False,
    B=0,
    RES: tl.constexpr = False,
    R=0,
    DEEP: tl.constexpr = False,
    DS=0,
    MAP=0,
):
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    c = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(tl.cdiv(K, BK)):
        kk = start * BK + k
        a = tl.load(X + r[:, None] * K + kk[None, :], (r[:, None] < M) & (kk[None, :] < K), other=0.0)
        b = tl.load(W + c[None, :] * K + kk[:, None], (c[None, :] < N) & (kk[:, None] < K), other=0.0)
        acc = tl.dot(a, b, acc, max_num_imprecise_acc=0)
    scale = tl.load(XS) * tl.load(WS)
    value = acc * scale
    if BIAS:
        value = (
            value.to(tl.float16).to(tl.float32)
            + tl.load(B + c, c < N, other=0.0).to(tl.float32)[None, :]
        )
    if RES:
        value = value.to(tl.float16).to(tl.float32) + tl.load(
            R + r[:, None] * N + c[None, :], (r[:, None] < M) & (c[None, :] < N), other=0.0
        ).to(tl.float32)
        value = value.to(tl.float16).to(tl.float32)
    if DEEP:
        index = tl.load(MAP + r, r < M, other=-1)
        extra = tl.load(
            DS + index[:, None] * N + c[None, :],
            (index[:, None] >= 0) & (r[:, None] < M) & (c[None, :] < N),
            other=0.0,
        ).to(tl.float32)
        value = value + extra
    tl.store(Y + r[:, None] * N + c[None, :], value, (r[:, None] < M) & (c[None, :] < N))


class Native:
    def __init__(self):
        self.lib = ctypes.CDLL(str(LIB_DIR.joinpath("self_gemm_native.so")))
        self.lib.fp4_gemm.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 4 + [ctypes.c_uint64]
        self.lib.fp4_gemm.restype = ctypes.c_int
        self.weights = {}
        self.unit_scale = torch.ones((), device="cuda", dtype=torch.float32)
        self.lib.fp4_project.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int] * 6 + [ctypes.c_uint64]
        self.lib.fp4_project.restype = ctypes.c_int

    def mm(self, x, w, xs, ws, fp4=False):
        m = x.shape[0]
        n = w.shape[0]
        k = x.shape[1] * (2 if fp4 else 1)
        y = torch.empty((m, n), device=x.device, dtype=torch.float32 if fp4 else torch.float16)
        if not fp4 and k >= 2048 and n <= 4096 and m <= 512:
            from engine.common.split_gemm import run

            return run(x, w, xs, ws, m=m)
        if fp4:
            packed, scales = self.packed_weight(w, ws, n, k)
            splits = 4 if m <= 64 and k % 256 == 0 else 1
            partial = (
                torch.empty((splits, m, n), device=x.device, dtype=torch.float32) if splits > 1 else y
            )
            status = self.lib.fp4_gemm(
                x.data_ptr(),
                packed.data_ptr(),
                xs.data_ptr(),
                scales.data_ptr(),
                partial.data_ptr(),
                y.data_ptr(),
                m,
                n,
                k,
                splits,
                torch.cuda.current_stream().cuda_stream,
            )
            if status:
                raise RuntimeError(f"FP4 launch error {status}")
        else:
            fp8_gemm[(triton.cdiv(m, 64), triton.cdiv(n, 64))](
                x, w, xs, ws, y, m, n, k, 64, 64, 64, num_warps=4, num_stages=3, enable_fp_fusion=False
            )
        return y

    def project(self, x, w, xs, ws, bias, m, residual=None, deepstack=None, token_map=None):
        n, k = w.shape
        if k >= 2048 and n <= 4096 and m <= 512:
            from engine.common.split_gemm import run

            return run(
                x,
                w,
                xs,
                ws,
                bias,
                m,
                round_before_bias=bias is not None,
                residual=residual,
                deepstack=deepstack,
                token_map=token_map,
            )
        y = torch.empty((m, n), device=x.device, dtype=torch.float16)
        fp8_gemm[(triton.cdiv(m, 64), triton.cdiv(n, 64))](
            x,
            w,
            xs,
            ws,
            y,
            m,
            n,
            k,
            64,
            64,
            64,
            BIAS=bias is not None,
            B=bias if bias is not None else 0,
            RES=residual is not None,
            R=residual if residual is not None else 0,
            DEEP=deepstack is not None,
            DS=deepstack if deepstack is not None else 0,
            MAP=token_map if token_map is not None else 0,
            num_warps=4,
            num_stages=3,
            enable_fp_fusion=False,
        )
        return y

    def packed_weight(self, w, ws, n, k):
        key = (w.data_ptr(), ws.data_ptr(), n, k)
        if key not in self.weights:
            rr = triton.cdiv(n, 128) * 128
            cc = triton.cdiv(k // 16, 4) * 4
            logical = (
                ws.reshape(rr // 128, cc // 4, 32, 4, 4)
                .permute(0, 3, 2, 1, 4)
                .contiguous()
                .reshape(rr, cc)[:n, : k // 16]
            )
            packed = w.reshape(n, k // 64, 32).permute(1, 0, 2).contiguous()
            scales = logical.reshape(n, k // 64, 4).permute(1, 0, 2).contiguous()
            self.weights[key] = (w, ws, packed, scales)
        _, _, packed, scales = self.weights[key]
        return packed, scales

    def project4(self, x, w, xs, ws, ag, wg, bias, m, bf16=False, residual=None):
        n = w.shape[0]
        k = w.shape[1] * 2
        pm = x.shape[0]
        packed, scales = self.packed_weight(w, ws, n, k)
        splits = 4 if pm <= 64 and k % 256 == 0 else 1
        p = torch.empty((splits, pm, n), device=x.device, dtype=torch.float32)
        out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
        ptr = lambda t: None if t is None else t.data_ptr()
        code = self.lib.fp4_project(
            *[ptr(t) for t in (x, packed, xs, scales, p, out, ag, wg, bias, residual)],
            m,
            n,
            k,
            pm,
            splits,
            int(bf16),
            torch.cuda.current_stream().cuda_stream,
        )
        if code:
            raise RuntimeError("FP4 project " + str(code))
        return out
