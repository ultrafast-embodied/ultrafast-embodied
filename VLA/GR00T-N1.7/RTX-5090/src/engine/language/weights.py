from engine import LIB_DIR

"""Stream QKV activation tiles and prefetched weights through shared TMA slots."""

import ctypes as C
import torch
import engine.language.layer as adapter


def tile_o(w, order):
    raw = w.view(torch.uint8).reshape(32, 64, 32, 64).permute(0, 2, 1, 3).contiguous()
    row = torch.arange(64, device=w.device)[:, None]
    col = torch.arange(64, device=w.device)[None, :]
    p = raw.gather(3, (col ^ (((row >> 1) & 3) * 16)).expand(32, 32, 64, 64)).contiguous()
    return p if order == 1 else p.transpose(0, 1).contiguous()


class StreamDispatch:
    def __init__(self, owner):
        self.packed = {}
        self.packed_down = {}
        self.packed_up = {}
        self.lib = C.CDLL(str(LIB_DIR.joinpath("kt_stream_native.so")))
        self.lib.run_text.argtypes = [adapter.Args, C.c_uint64]
        self.lib.run_text.restype = C.c_int
        self.packed_o = {}
        with torch.no_grad():
            for layer in owner.l.layers:
                w = layer.self_attn.o_proj.q
                self.packed_o[w.data_ptr()] = tile_o(w, 1)
                w = layer.self_attn.packed_qkv_weight
                raw = w.view(torch.uint8).reshape(32, 128, 32, 64).permute(0, 2, 1, 3).contiguous()
                row = torch.arange(128, device=w.device)[:, None]
                col = torch.arange(64, device=w.device)[None, :]
                self.packed[w.data_ptr()] = raw.gather(
                    3, (col ^ (((row >> 1) & 3) * 16)).expand(32, 32, 128, 64)
                ).contiguous()
                layer._mega_gu = torch.cat([layer.mlp.gate_proj.q, layer.mlp.up_proj.q]).contiguous()
                w = layer._mega_gu
                raw = w.view(torch.uint8).reshape(128, 96, 32, 64).permute(0, 2, 1, 3).contiguous()
                row = torch.arange(96, device=w.device)[:, None]
                col = torch.arange(64, device=w.device)[None, :]
                self.packed_up[w.data_ptr()] = (
                    raw.gather(3, (col ^ (((row >> 1) & 3) * 16)).expand(128, 32, 96, 64))
                    .contiguous()
                    .reshape(2, 64, 32, 96, 64)
                    .permute(1, 2, 0, 3, 4)
                    .contiguous()
                )
                w = layer.mlp.down_proj.q
                raw = w.view(torch.uint8).reshape(32, 64, 96, 64).permute(0, 2, 1, 3).contiguous()
                row = torch.arange(64, device=w.device)[:, None]
                col = torch.arange(64, device=w.device)[None, :]
                self.packed_down[w.data_ptr()] = raw.gather(
                    3, (col ^ (((row >> 1) & 3) * 16)).expand(32, 96, 64, 64)
                ).contiguous()

    def run_text(self, args, stream):
        args.ow = self.packed_o[args.ow].data_ptr()
        args.qw = self.packed[args.qw].data_ptr()
        args.dw = self.packed_down[args.dw].data_ptr()
        args.uw = self.packed_up[args.uw].data_ptr()
        return self.lib.run_text(args, stream)


def install(owner):
    dispatch = StreamDispatch(owner)
    for layer in owner.l.layers:
        layer._stream_dispatch = dispatch
