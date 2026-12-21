import torch
import triton
import triton.language as tl


@triton.jit
def patch_projection(
    X,
    W,
    B,
    P,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    c = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(tl.cdiv(K, BK)):
        kk = i * BK + k
        x = tl.load(
            X + r[:, None] * K + kk[None, :], (r[:, None] < M) & (kk[None, :] < K), other=0.0
        ).to(tl.float16)
        w = tl.load(W + c[None, :] * K + kk[:, None], (c[None, :] < N) & (kk[:, None] < K), other=0.0)
        acc = tl.dot(x, w, acc, input_precision="ieee")
    v = (
        (acc.to(tl.float16).to(tl.float32) + tl.load(B + c, c < N, other=0.0).to(tl.float32)[None, :])
        .to(tl.float16)
        .to(tl.float32)
    )
    v = v + tl.load(P + r[:, None] * N + c[None, :], (r[:, None] < M) & (c[None, :] < N), other=0.0).to(
        tl.float32
    )
    tl.store(Y + r[:, None] * N + c[None, :], v, (r[:, None] < M) & (c[None, :] < N))


def patch(self, pixels):
    proj = self.v.patch_embed.proj
    m = pixels.shape[0]
    w = proj.weight
    n = w.shape[0]
    k = w.numel() // n
    y = torch.empty((m, n), device=pixels.device, dtype=torch.float16)
    bm = 32
    patch_projection[(triton.cdiv(m, bm), triton.cdiv(n, 128))](
        pixels,
        w,
        proj.bias,
        self.vpos,
        y,
        m,
        n,
        k,
        bm,
        128,
        64,
        num_warps=4,
        num_stages=4,
        enable_fp_fusion=False,
    )
    return y
