from engine import LIB_DIR

import ctypes as C
import torch


def packd(dw, b, num):
    raw = dw.view(48, 12, 8, 1152)
    out = raw.clone()
    tid = torch.arange(32, device=dw.device)[None, :, None, None]
    h = torch.arange(2, device=dw.device)[:, None, None, None]
    j = torch.arange(4, device=dw.device)[None, None, :, None]
    row = h * 16 + tid // 4 + j // 2 * 8
    col = (tid % 4 * 4 + (j % 2) * 16) ^ ((row & 4) * 4)
    ix = (row * 32 + col + torch.arange(4, device=dw.device)).reshape(-1)
    out[:, b : b + num, :, :1024] = raw[:, b : b + num, :, :1024].index_select(3, ix)
    out[:, b : b + num, :, 1024:] = (
        raw[:, b : b + num, :, 1024:]
        .reshape(48, num, 8, 4, 8, 4)
        .transpose(3, 4)
        .reshape(48, num, 8, 128)
    )
    return out


def pack_weights(up, down, up_width=128):
    def swizzle(w, k, n):
        w = w.view(k, n, 2, 16)
        ix = (
            torch.arange(2, device=w.device)[None, None, :, None]
            ^ ((torch.arange(n, device=w.device)[None, :, None, None] & 4) // 4)
        ).expand(k, n, 2, 16)
        return w.gather(2, ix).contiguous()

    uw = swizzle(up.mega_q, 24, 6144).view(24, 6144 // up_width, up_width * 32).permute(1, 0, 2)
    us = up.mega_s.view(torch.uint8).view(24, 6144 // up_width, up_width * 4).permute(1, 0, 2)
    dw = swizzle(down.mega_q, 96, 1536).view(3, 8, 4, 1, 48, 1024).permute(4, 0, 2, 1, 3, 5)
    ds = down.mega_s.view(torch.uint8).view(3, 8, 4, 1, 48, 128).permute(4, 0, 2, 1, 3, 5)
    # Keep all quantization bytes and scale factors. The direct-load batches are
    # stored in the same lane order as the corresponding ldmatrix fragments.
    raw_up = torch.cat((uw, us), dim=-1).contiguous()
    raw_down = torch.cat((dw, ds), dim=-1).contiguous()
    return raw_up, packd(raw_down, 6, 4)


from engine.dit.packing import prepare
from engine.dit.attention import FArgs, FFIELDS, pointers, checked

lib = C.CDLL(str(LIB_DIR.joinpath("ffn_tma.so")))
lib.run_down48.argtypes = [FArgs, C.c_uint64]
lib.run_down48.restype = C.c_int


def feedforward(self, j, h):
    d = self.layers[j]
    up, down = d["up"], d["down"]
    prepare(up)
    prepare(down)
    if "_tma_ffn" not in d:
        uw, dw = pack_weights(up, down)
        d["_tma_ffn"] = dict(
            x=torch.empty(3 * 24 * 576, dtype=torch.uint8, device=h.device),
            xs=torch.empty(128 * 96, dtype=torch.uint8, device=h.device),
            q=torch.empty(3 * 12 * 8 * 576, dtype=torch.uint8, device=h.device),
            s=torch.empty((96, 48, 4), dtype=torch.uint8, device=h.device),
            partial=torch.empty(1, dtype=torch.float32, device=h.device),
            out=torch.empty_like(h),
            ready=torch.zeros(512, dtype=torch.int32, device=h.device),
            uw=uw,
            dw=dw,
            us=up.mega_s,
            ds=down.mega_s,
            ug=up.global_scale,
            dg=down.global_scale,
            ub=up.bias,
            db=down.bias,
        )
    t = d["_tma_ffn"]
    t["residual"] = h
    checked(lib.run_down48(FArgs(*pointers(t, FFIELDS)), torch.cuda.current_stream().cuda_stream))
    return t["out"]
