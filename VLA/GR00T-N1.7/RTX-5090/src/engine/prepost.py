"""Single-kernel implementations of small device pre/post/update Blocks."""
import torch, triton
import triton.language as tl


@triton.jit
def image_patch(RAW, RI, RW, PIX, IMG, B: tl.constexpr):
    # One frame per view. The two temporal slots reference that same frame.
    j = tl.program_id(0) * B + tl.arange(0, B)
    ok = j < 512 * 768
    i = (j // 256) * 512 + j % 256
    patch = i // 1536
    v = i % 1536
    camera = patch // 256
    p = patch % 256
    gh = (p // 32) * 2 + (p // 2) % 2
    gw = (p // 4) % 8 * 2 + p % 2
    y = gh * 16 + v // 16 % 16
    x = gw * 16 + v % 16
    c = v // 512
    x0 = tl.load(RI + x * 2, ok, other=0).to(tl.int32)
    x1 = tl.load(RI + x * 2 + 1, ok, other=0).to(tl.int32)
    y0 = tl.load(RI + y * 2, ok, other=0).to(tl.int32)
    y1 = tl.load(RI + y * 2 + 1, ok, other=0).to(tl.int32)
    wx0 = tl.load(RW + x * 2, ok, other=0).to(tl.int32)
    wx1 = tl.load(RW + x * 2 + 1, ok, other=0).to(tl.int32)
    wy0 = tl.load(RW + y * 2, ok, other=0).to(tl.int32)
    wy1 = tl.load(RW + y * 2 + 1, ok, other=0).to(tl.int32)
    base = camera * 256 * 256 * 3 + c
    a = tl.load(RAW + base + ((y0 + 6) * 256 + x0 + 6) * 3, ok, other=0).to(tl.int32)
    b = tl.load(RAW + base + ((y0 + 6) * 256 + x1 + 6) * 3, ok, other=0).to(tl.int32)
    d = tl.load(RAW + base + ((y1 + 6) * 256 + x0 + 6) * 3, ok, other=0).to(tl.int32)
    e = tl.load(RAW + base + ((y1 + 6) * 256 + x1 + 6) * 3, ok, other=0).to(tl.int32)
    v0 = (a * wx0 + b * wx1) >> 4
    v1 = (d * wx0 + e * wx1) >> 4
    z = (((v0 * wy0) >> 16) + ((v1 * wy1) >> 16) + 2) >> 2
    tl.store(IMG + base + (y * 256 + x) * 3, z.to(tl.uint8), ok)
    # TensorIterator division by a CPU scalar uses a precomputed reciprocal.
    f = (z.to(tl.float32) - 127.5) * (1.0 / 127.5)
    tl.store(PIX + i, f, ok)
    tl.store(PIX + i + 256, f, ok)


@triton.jit
def state_norm(X, MIN, MAX, VALID, Y, N: tl.constexpr, B: tl.constexpr):
    c = tl.arange(0, B)
    valid = c < N
    lo = tl.load(MIN + c, valid, other=0).to(tl.float64)
    hi = tl.load(MAX + c, valid, other=1).to(tl.float64)
    raw = tl.load(X + c, valid, other=0).to(tl.float64)
    z = ((raw - lo) / (hi - lo)).to(tl.float32)
    z = tl.minimum(tl.maximum(2.0 * z - 1.0, -1.0), 1.0)
    take = tl.load(VALID + c, valid, other=0)
    tl.store(Y + c, tl.where(valid & take, z, 0.0).to(tl.bfloat16), c < 132)


@triton.jit
def action_decode(A, MIN, MAX, Y, N: tl.constexpr, T: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    ok = i < T * N
    x = tl.load(A + i // N * 132 + i % N, ok, other=0).to(tl.float32)
    z = (tl.minimum(tl.maximum(x, -1.0), 1.0) + 1.0) * 0.5
    lo = tl.load(MIN + i % N, ok, other=0).to(tl.float64)
    hi = tl.load(MAX + i % N, ok, other=0).to(tl.float64)
    out = z.to(tl.float64) * (hi - lo) + lo
    tl.store(Y + i, out, ok)


def KI(self):
    self.mark("KI")
    self.processed_images = torch.empty((2, 256, 256, 3), device="cuda", dtype=torch.uint8)
    self.pixels = torch.empty((512, 1536), device="cuda", dtype=torch.float32)
    image_patch[(triton.cdiv(512 * 768, 128),)](
        self.raw,
        self.ri,
        self.rw,
        self.pixels,
        self.processed_images,
        128,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return self.pixels


def KS(self):
    self.mark("KS")
    self.state = torch.empty((1, 1, 132), device="cuda", dtype=torch.bfloat16)
    state_norm[(1,)](
        self.raw_state,
        self.smin,
        self.smax,
        self.svalid,
        self.state,
        self.raw_state.numel(),
        256,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return self.state


def KD(self):
    self.mark("KD")
    n = len(self.amin)
    t = len(self.mod["action"].delta_indices)
    self.decoded = self.cpu_out
    action_decode[(triton.cdiv(t * n, 256),)](
        self.actions, self.amin, self.amax, self.decoded, n, t, 256, num_warps=4, enable_fp_fusion=False
    )
