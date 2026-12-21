import torch
import triton
import triton.language as tl


@triton.jit
def _encode(
    X,
    G,
    Q,
    S,
    N: tl.constexpr,
    B: tl.constexpr,
    C: tl.constexpr = 1,
    R: tl.constexpr = 1,
    LAYOUT: tl.constexpr = False,
):
    group = tl.program_id(0) * B + tl.arange(0, B)
    lane = tl.arange(0, 16)
    x = tl.load(X + group[:, None] * 16 + lane[None, :], group[:, None] < R * C, other=0).to(tl.float32)
    v = tl.div_rn(x, tl.load(G))
    a = tl.max(tl.abs(v), 1)
    s = tl.minimum(a * (1.0 / 6.0), 448.0).to(tl.float8e4nv).to(tl.float32)
    z = tl.div_rn(v, tl.where(s == 0, 1.0, s)[:, None])
    az = tl.abs(z)
    c = tl.full((B, 16), 0, tl.int32)
    c = tl.where(az > 0.25, 1, c)
    c = tl.where(az >= 0.75, 2, c)
    c = tl.where(az > 1.25, 3, c)
    c = tl.where(az >= 1.75, 4, c)
    c = tl.where(az > 2.5, 5, c)
    c = tl.where(az >= 3.5, 6, c)
    c = tl.where(az > 5.0, 7, c)
    c = c | ((z.to(tl.int32, bitcast=True) >> 28) & 8)
    packed = tl.sum(tl.reshape(c, (B, 8, 2)) * tl.where(tl.arange(0, 2)[None, None, :] == 0, 1, 16), 2)
    tl.store(Q + group[:, None] * 8 + tl.arange(0, 8)[None, :], packed, group[:, None] < N)
    if LAYOUT:
        row = group // C
        col = group % C
        idx = (
            ((row // 128) * ((C + 3) // 4) + col // 4) * 512
            + (row % 32) * 16
            + ((row % 128) // 32) * 4
            + col % 4
        )
        tl.store(S + idx, s.to(tl.float8e4nv), group < N)
    else:
        tl.store(S + group, s.to(tl.float8e4nv), group < N)


def activation(x, global_scale=None):
    x = x.contiguous()
    g = torch.ones((), device=x.device) if global_scale is None else global_scale
    q = torch.empty((*x.shape[:-1], x.shape[-1] // 2), device=x.device, dtype=torch.uint8)
    s = torch.empty((*x.shape[:-1], x.shape[-1] // 16), device=x.device, dtype=torch.float8_e4m3fn)
    n = x.numel() // 16
    _encode[(triton.cdiv(n, 32),)](
        x,
        g,
        q,
        s,
        n,
        32,
        x.shape[-1] // 16,
        x.numel() // x.shape[-1],
        num_warps=4,
        enable_fp_fusion=False,
    )
    return q, s, g


def activation_padded_layout(x, global_scale=None):
    x = x.contiguous()
    m, k = x.shape
    padded_m = triton.cdiv(m, 16) * 16
    g = torch.ones((), device=x.device) if global_scale is None else global_scale
    q = torch.empty((padded_m, k // 2), device=x.device, dtype=torch.uint8)
    # GEMM scale layout requires full zero padding to 128 rows.
    s = torch.zeros(
        (triton.cdiv(padded_m, 128) * 128 * triton.cdiv(k // 16, 4) * 4,),
        device=x.device,
        dtype=torch.float8_e4m3fn,
    )
    n = padded_m * (k // 16)
    _encode[(triton.cdiv(n, 32),)](
        x, g, q, s, n, 32, k // 16, m, True, num_warps=4, enable_fp_fusion=False
    )
    return q, s, g
