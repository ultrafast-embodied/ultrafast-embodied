"""Floating projections for unquantized auxiliary layers, without a BLAS backend."""
import types
import torch, triton
import triton.language as tl


@triton.jit
def floating_gemm(
    X,
    W,
    B,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    ROUND: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    c = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for z in range(tl.cdiv(K, BK)):
        kk = z * BK + k
        a = tl.load(X + r[:, None] * K + kk[None, :], (r[:, None] < M) & (kk[None, :] < K), other=0.0)
        b = tl.load(
            W + c[None, :] * S0 + kk[:, None] * S1, (c[None, :] < N) & (kk[:, None] < K), other=0.0
        )
        acc = tl.dot(a, b, acc, input_precision="ieee")
    if ROUND:
        acc = acc.to(Y.dtype.element_ty).to(tl.float32)
    if HAS_BIAS:
        acc = acc + tl.load(B + c, c < N, other=0.0).to(tl.float32)[None, :]
    tl.store(Y + r[:, None] * N + c[None, :], acc, (r[:, None] < M) & (c[None, :] < N))


def linear(x, w, bias=None, round_before_bias=False):
    x = x.contiguous()
    k = x.shape[-1]
    m = x.numel() // k
    n = w.shape[0]
    if k >= 1024 and m <= 64 and x.dtype != torch.float32:
        from engine.common.split_gemm import run

        return run(x, w, bias=bias, round_before_bias=round_before_bias).reshape(*x.shape[:-1], n)
    y = torch.empty((*x.shape[:-1], n), device=x.device, dtype=x.dtype)
    floating_gemm[(triton.cdiv(m, 16), triton.cdiv(n, 64))](
        x,
        w,
        bias,
        y,
        m,
        n,
        k,
        *w.stride(),
        bias is not None,
        round_before_bias,
        16,
        64,
        32,
        num_warps=4,
        num_stages=2,
        enable_fp_fusion=False
    )
    return y


def category_forward(self, x, cat_ids):
    assert x.shape[0] == 1
    w = self._selected_w
    b = self._selected_b
    return linear(x, w, b, True)


def linear_forward(self, x):
    return linear(x, self.weight, self.bias)


def prepare(model, embodiment):
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            module.forward = types.MethodType(linear_forward, module)
        elif module.__class__.__name__ == "CategorySpecificLinear":
            module.register_buffer("_selected_w", module.W[embodiment][0].transpose(0, 1).contiguous())
            module.register_buffer("_selected_b", module.b[embodiment][0].contiguous())
            module.forward = types.MethodType(category_forward, module)
