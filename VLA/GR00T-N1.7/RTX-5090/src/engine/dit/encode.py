"""Action encoding with cached fixed timesteps and fused projection epilogues."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def first(
    X,
    W,
    B,
    TAU,
    STEP,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    NT: tl.constexpr,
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
        x = tl.load(X + r[:, None] * K + kk[None, :], (r[:, None] < M) & (kk[None, :] < K), other=0.0)
        w = tl.load(W + c[None, :] * K + kk[:, None], (c[None, :] < N) & (kk[:, None] < K), other=0.0)
        acc = tl.dot(x, w, acc, input_precision="ieee")
    v = acc.to(tl.bfloat16).to(tl.float32) + tl.load(B + c, c < N, other=0.0).to(tl.float32)[None, :]
    tl.store(Y + r[:, None] * N + c[None, :], v, (r[:, None] < M) & (c[None, :] < N))


def prepare(owner):
    from engine.common.split_gemm import split_main

    a = owner.a.action_encoder
    w = a.W2._selected_w
    n, k = w.shape
    x = torch.cat(
        (torch.zeros((4, k // 2), device="cuda", dtype=torch.bfloat16), owner._action_tau), 1
    ).contiguous()
    p = torch.empty((4, 4, n), device="cuda", dtype=torch.float32)
    split_main[(1, triton.cdiv(n, 64), 4)](
        x,
        w,
        p,
        4,
        n,
        k,
        *w.stride(),
        False,
        4,
        16,
        64,
        64,
        num_warps=4,
        num_stages=3,
        enable_fp_fusion=False
    )
    owner._tau_partials = p[2:].permute(1, 0, 2).contiguous()


@triton.jit
def middle_static(
    P, CACHE, STEP, B, Y, M: tl.constexpr, N: tl.constexpr, SPLITS: tl.constexpr, BLOCK: tl.constexpr
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < M * N
    v = tl.full((BLOCK,), 0.0, tl.float32)
    for split in tl.static_range(2):
        v = v + tl.load(P + split * M * N + i, valid, other=0.0)
    step = 0
    for split in tl.static_range(2):
        v = v + tl.load(CACHE + (step * 2 + split) * N + i % N, valid, other=0.0)
    v = (
        (v.to(tl.bfloat16).to(tl.float32) + tl.load(B + i % N, valid, other=0.0).to(tl.float32))
        .to(tl.bfloat16)
        .to(tl.float16)
        .to(tl.float32)
    )
    v = tl.div_rn(v, 1.0 + libdevice.exp(-v)).to(tl.float16).to(tl.bfloat16)
    tl.store(Y + i, v, valid)


@triton.jit
def last_static(
    P, B, POS, SF, Y, M: tl.constexpr, N: tl.constexpr, SPLITS: tl.constexpr, BLOCK: tl.constexpr
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < (M + 1) * N
    row = i // N
    c = i % N
    v = tl.full((BLOCK,), 0.0, tl.float32)
    for split in tl.static_range(SPLITS):
        v = v + tl.load(P + split * M * N + (row - 1) * N + c, valid & (row > 0), other=0.0)
    v = (
        (v.to(tl.bfloat16).to(tl.float32) + tl.load(B + c, valid, other=0.0).to(tl.float32))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    v = v + tl.load(POS + (row - 1) * N + c, valid & (row > 0), other=0.0).to(tl.float32)
    sf = tl.load(SF + c, valid & (row == 0), other=0.0)
    tl.store(Y + i, tl.where(row == 0, sf, v.to(tl.bfloat16)), valid)


def KE_static(self, it):
    from engine.common.split_gemm import split_main

    a = self.a.action_encoder
    m = self.actions.shape[1]
    n = a.W1._selected_w.shape[0]
    nt = self._action_tau.shape[-1]
    x = torch.empty((m, n), device=self.actions.device, dtype=torch.bfloat16)
    first[(triton.cdiv(m, 16), triton.cdiv(max(n, nt), 64))](
        self.actions,
        a.W1._selected_w,
        a.W1._selected_b,
        self._action_tau,
        self.step,
        x,
        m,
        n,
        self.actions.shape[-1],
        nt,
        16,
        64,
        32,
        num_warps=4,
        num_stages=2,
        enable_fp_fusion=False,
    )
    w = a.W2._selected_w
    n, k = w.shape
    k = k // 2
    p = torch.empty((2, m, n), device=x.device, dtype=torch.float32)
    y = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    split_main[(triton.cdiv(m, 16), triton.cdiv(n, 64), 2)](
        x,
        w,
        p,
        m,
        n,
        k,
        *w.stride(),
        False,
        2,
        16,
        64,
        64,
        num_warps=4,
        num_stages=3,
        enable_fp_fusion=False
    )
    middle_static[(triton.cdiv(m * n, 256),)](
        p,
        self._tau_partials[it],
        self.step,
        a.W2._selected_b,
        y,
        m,
        n,
        4,
        256,
        num_warps=4,
        enable_fp_fusion=False,
    )
    w = a.W3._selected_w
    n, k = w.shape
    p = torch.empty((4, m, n), device=x.device, dtype=torch.float32)
    split_main[(triton.cdiv(m, 16), triton.cdiv(n, 64), 4)](
        y,
        w,
        p,
        m,
        n,
        k,
        *w.stride(),
        False,
        4,
        16,
        64,
        64,
        num_warps=4,
        num_stages=3,
        enable_fp_fusion=False
    )
    h = torch.empty((1, m + 1, n), device=x.device, dtype=torch.bfloat16)
    last_static[(triton.cdiv(h.numel(), 256),)](
        p,
        a.W3._selected_b,
        self._action_pos,
        self.sf,
        h,
        m,
        n,
        4,
        256,
        num_warps=4,
        enable_fp_fusion=False,
    )
    self.qdit.current_modulation = self.qdit.modulation_table[it : it + 1]
    return h, self.qdit.time_table[it : it + 1], self._step_ids[it : it + 1]
