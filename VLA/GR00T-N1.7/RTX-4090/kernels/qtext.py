"""Calibrated orthogonal INT8 projections with a scale per token and per output."""
from pathlib import Path
import numpy as np
import torch
from model import stream, arg
from .int8 import ILinear
from .vision import build


def walsh(size):
    # Equal gain in the forward and weight transforms preserves the dot product.
    h = torch.ones((1, 1), device="cuda", dtype=torch.float32)
    while h.shape[0] < size:
        h = torch.cat([torch.cat([h,h],1), torch.cat([h,-h],1)])
    h = h / size**0.5
    return h if size == 256 else h.bfloat16()


def signs(w, rng):
    return torch.randint(0, 2, (w.size(1),), device=w.device, generator=rng).float().mul(2).sub(1)


class Rotated:
    """Mode 0 includes RMSNorm, mode 2 includes SwiGLU, modes 1 and 3 take raw inputs."""
    def __init__(self, w, rms, sign, power, h, mode, bias=None):
        width = h.shape[0]
        self.lib = build("wide" if width == 256 else "rotate")
        self.mode = mode
        self.d = w.shape[1]
        a = torch.tensor(rms, device=w.device)
        s = a.clamp(min=1.e-6)**power * sign
        self.inv = 1./s
        z = ((w.float()*s).view(-1,width).to(h.dtype) @ h).view_as(w)
        self.lin = ILinear(z, bias)

    def __call__(self, x, norm=None, res=None):
        m = x.shape[1]
        q = torch.empty((m, self.d), device=x.device, dtype=torch.int8)
        a = torch.empty(m, device=x.device, dtype=torch.float32)
        weight = norm.weight if norm is not None else None
        if hasattr(self,"prefetch"):
            lib,c,method=self.prefetch
            lib.smpref(stream(),arg(x),arg(weight),arg(self.inv),arg(q),arg(a),m,self.mode,
                       arg(self.lin.w),min(c,self.lin.w.numel()//(128*m)),method)
        else:
            self.lib.rotate(stream(), arg(x), arg(weight), arg(self.inv), arg(q), arg(a), m, self.mode)
        return self.lin((q,a), res)


def setup(b):
    rng = torch.Generator(device="cuda").manual_seed(20261212)
    h = walsh(256)
    b.ints = []
    with np.load(Path(__file__).with_name("ranges.npz"), allow_pickle=False) as stats:
        for i, l in enumerate(b.m.l.layers):
            a = l.self_attn
            wq = torch.cat([a.q_proj.weight, a.k_proj.weight, a.v_proj.weight])
            wu = torch.cat([l.mlp.gate_proj.weight, l.mlp.up_proj.weight])
            matrices = [wq, a.o_proj.weight, wu, l.mlp.down_proj.weight]
            ops = {}
            for key,w,power,mode in zip("qoud", matrices, (.4,.5,.5,.4), (0,1,0,2)):
                sign = signs(w, rng)
                # The first down projection is sensitive to activation outliers.
                if i == 0 and key == "d":
                    continue
                ops[key] = Rotated(w, stats[str(i)+key][1], sign, power, h, mode)
                if b.rev:
                    count,method={"q":(64,0),"o":(32,0),"u":(32,1),"d":(96,1)}[key]
                    ops[key].prefetch=build("ipref"),count,method
            b.ints.append(ops)
    assert len(b.ints) == len(b.m.l.layers) == 16
