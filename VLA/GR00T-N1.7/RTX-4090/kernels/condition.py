"""Four VL conditioner blocks, with residual writes folded into INT8 GEMMs."""
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from flash_attn import flash_attn_func
from .qtext import Rotated, signs, walsh


def pack(*layers):
    return torch.cat([l.weight for l in layers]), torch.cat([l.bias for l in layers])


class Condition:
    def __init__(self, head):
        self.params = []
        with np.load(Path(__file__).with_name("cond.npz"), allow_pickle=False) as z:
            self.smooth = dict(z)
        self.rng = torch.Generator(device="cuda").manual_seed(20261212)
        self.h = walsh(64)
        for i, b in enumerate(head.vl_self_attention.transformer_blocks):
            assert b.pos_embed is None
            a = b.attn1
            ops = [pack(a.to_q,a.to_k,a.to_v), pack(a.to_out[0]),
                   pack(b.ff.net[0].proj), pack(b.ff.net[2])]
            self.params.append((b, *[self.make_rot(w,bias,str(i)+key)
                                     for key,(w,bias) in zip("qoud",ops)]))

    def make_rot(self, w, b, key):
        mode = 3 if w.size(1) == 8192 else 1
        return Rotated(w, self.smooth[key], signs(w,self.rng), .4, self.h, mode, b)

    def __call__(self, x):
        l = x.shape[1]
        for b,att,o,up,down in self.params:
            y = att(b.norm1(x)).view(1,l,3,b.attn1.heads,-1)
            z = flash_attn_func(*y.unbind(2))
            x = o(z.reshape(1,l,2048), res=x)
            y = F.gelu(up(b.norm3(x)), approximate=b.ff.net[0].approximate)
            x = down(y, res=x)
        return x
