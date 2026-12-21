"""Logical encoding and native CUDA13 low precision matrix backend."""


import torch
import torch.nn.functional as F

LEVELS = (0, 0.5, 1, 1.5, 2, 3, 4, 6)
_CONSTANTS = {}


def constants(device):
    key = str(device)
    if key not in _CONSTANTS:
        _CONSTANTS[key] = (
            torch.tensor(LEVELS, device=device),
            torch.tensor([0, 9, 2, 11, 4, 13, 6, 15], device=device),
        )
    return _CONSTANTS[key]


def e2m1(x):
    a = x.abs()
    lut, priority = constants(x.device)
    # Among equidistant codes choose even low mantissa bit.
    dist = (a[..., None] - lut).abs()
    best = dist.amin(-1, keepdim=True)
    code = torch.where(dist == best, priority, 100).argmin(-1).to(torch.uint8)
    return code | (torch.signbit(x).to(torch.uint8) * 8)


def decode4(c):
    lut, _ = constants(c.device)
    return lut[(c & 7).long()] * torch.where((c & 8) > 0, -1, 1)


def fp8_weight(w):
    w = w.half().float()
    s = torch.tensor(max(w.abs().amax().item() / 448, 1e-12), device=w.device, dtype=torch.float32)
    return (w / s).clamp(-448, 448).to(torch.float8_e4m3fn), s


def nvfp4(x, global_scale=None, weight=False):
    if not weight:
        from engine.common.fused_quantization import activation

        return activation(x, global_scale)
    x = x.float()
    g = (
        (
            torch.tensor(max(x.abs().amax().item() / 2688, 1e-12), device=x.device, dtype=torch.float32)
            if weight
            else torch.ones((), device=x.device)
        )
        if global_scale is None
        else global_scale
    )
    v = (x / g).reshape(*x.shape[:-1], -1, 16)
    amax = v.abs().amax(-1)
    raw = (amax / 6).clamp(max=448)
    s = raw.to(torch.float8_e4m3fn).float()
    codes = s.to(torch.float8_e4m3fn).view(torch.uint8)
    if weight:
        codes = codes + ((s < raw) & (codes < 126)).to(torch.uint8)
        s = codes.view(torch.float8_e4m3fn).float()

    def enc(scale):
        return e2m1(v / torch.where(scale == 0, 1, scale)[..., None])

    q = enc(s)
    if weight:
        err = ((v - decode4(q) * s[..., None]) ** 2).sum(-1)
        for step in range(1, 5):
            c = (codes.to(torch.int16) - step).clamp_min(1).to(torch.uint8)
            ss = c.view(torch.float8_e4m3fn).float()
            qq = enc(ss)
            ee = ((v - decode4(qq) * ss[..., None]) ** 2).sum(-1)
            take = (ee < err) & (amax > 0)
            s = torch.where(take, ss, s)
            q = torch.where(take[..., None], qq, q)
            err = torch.where(take, ee, err)
    q = q.flatten(-2)
    packed = q[..., 0::2] | (q[..., 1::2] << 4)
    return packed, s.to(torch.float8_e4m3fn), g


def scale_layout(scales):
    r, c = scales.shape
    rr = (r + 127) // 128 * 128
    cc = (c + 3) // 4 * 4
    padded = F.pad(scales.float(), (0, cc - c, 0, rr - r)).to(torch.float8_e4m3fn)
    return padded.view(rr // 128, 4, 32, cc // 4, 4).permute(0, 3, 2, 1, 4).contiguous().flatten()
