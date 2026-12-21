"""Merger down epilogue + token assembly + first text RMSNorm/FP8 input."""
import torch, triton
import triton.language as tl


@triton.jit
def fp8_scale(x, s):
    inv = tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0,$1;",
        constraints="=f,f",
        args=[s],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    return x * inv


@triton.jit
def finish(
    P,
    XS,
    WS,
    BIAS,
    EMB,
    MAP,
    W,
    S,
    Y,
    Q,
    L: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    EPS: tl.constexpr,
):
    row = tl.program_id(0)
    c = tl.arange(0, N)
    valid = row < L
    index = tl.load(MAP + row, valid, other=-1)
    take = valid & (index >= 0)
    v = tl.full((N,), 0.0, tl.float32)
    for split in tl.static_range(4):
        v = v + tl.load(P + split * M * N + index * N + c, take, other=0.0)
    v = (v * (tl.load(XS) * tl.load(WS))).to(tl.float16).to(tl.float32)
    v = (v + tl.load(BIAS + c).to(tl.float32)).to(tl.float16).to(tl.float32)
    emb = tl.load(EMB + row * N + c, valid & (index < 0), other=0.0).to(tl.float32)
    x = tl.where(take, v, emb)
    tl.store(Y + row * N + c, x, valid)
    variance = tl.sum(x * x, 0) / N
    z = (x * tl.rsqrt(variance + EPS)).to(tl.float16).to(tl.float32)
    z = (z * tl.load(W + c).to(tl.float32)).to(tl.float16).to(tl.float32)
    z = tl.minimum(tl.maximum(fp8_scale(z, tl.load(S)), -448.0), 448.0)
    tl.store(
        Q
        + (row // 32 * 32 + c // 64) * 2048
        + (row % 32) * 64
        + ((c % 64) ^ (((row % 32 >> 1) & 3) * 16)),
        z.to(tl.float8e4nv),
    )


def KVm(self, h):
    from engine.common.normalization import normalized
    from engine.conditioning.tma import merger_part
    from engine.vision.merger import finish_gelu

    self.mark("KVm")
    merger = self.v.merger
    h = h.reshape(-1, merger.hidden_size) if merger.use_postshuffle_norm else h
    _, q = normalized(h, merger.norm, merger.linear_fc1.activation_scale)
    q = q.reshape(-1, merger.hidden_size)
    m = q.shape[0]
    up = merger.linear_fc1
    down = merger.linear_fc2
    n, k = up.q.shape
    p = torch.empty((4, m, n), device=h.device, dtype=torch.float32)
    aq = torch.empty((m, n), device=h.device, dtype=torch.float8_e4m3fn)
    merger_part(up, q, p)
    finish_gelu[(triton.cdiv(m * n, 256),)](
        p,
        up.activation_scale,
        up.scale,
        up.bias,
        down.activation_scale,
        aq,
        m,
        n,
        256,
        num_warps=4,
        enable_fp_fusion=False,
    )
    n, k = down.q.shape
    p = torch.empty((4, m, n), device=h.device, dtype=torch.float32)
    merger_part(down, aq, p)
    y = torch.empty_like(self.emb)
    l = y.shape[1]
    layer = self.l.layers[0]
    self._kvm_xq = torch.empty((160, n), device=h.device, dtype=torch.float8_e4m3fn)
    finish[(160,)](
        p,
        down.activation_scale,
        down.scale,
        down.bias,
        self.emb,
        self.deepstack_map,
        layer.input_layernorm.weight,
        layer.self_attn.q_proj.activation_scale,
        y,
        self._kvm_xq,
        l,
        m,
        n,
        layer.input_layernorm.variance_epsilon,
        num_warps=4,
        enable_fp_fusion=False,
    )
    layer._kvm_h = y
    layer._kvm_xq = self._kvm_xq
    self._kvm_h = y
    return y
