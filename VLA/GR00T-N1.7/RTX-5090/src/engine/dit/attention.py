from engine import LIB_DIR
import ctypes as C


import torch

FFIELDS = "x xs uw us dw ds ug dg ub db residual q s partial out ready smids".split()
AFIELDS = "residual scale shift x xs qw qws qg qb k v indices ow ows og ob partial out qkv aq as smids".split()


class FArgs(C.Structure):
    _fields_ = [(k, C.c_void_p) for k in FFIELDS]


class AArgs(C.Structure):
    _fields_ = [(k, C.c_void_p) for k in AFIELDS] + [
        ("nk", C.c_int),
        ("nv", C.c_int),
        ("eps", C.c_float),
    ]


def pointers(values, keys):
    return [0 if values.get(k) is None else values[k].data_ptr() for k in keys]


def checked(code):
    if code:
        raise RuntimeError(f"Block CUDA launch: {code}")


from engine.dit.packing import prepare as prepare_projection, prepare_output as prepare_head_output

alib = C.CDLL(str(LIB_DIR.joinpath("attention_pdl.so")))
for name in ("run_self", "run_cross"):
    getattr(alib, name).argtypes = [AArgs, C.c_int, C.c_uint64]


def allocate(h, shape, dtype=torch.uint8):
    return torch.empty(shape, device=h.device, dtype=dtype)


def attention(self, j, h, temb, mask):
    d = self.layers[j]
    is_self = bool(j % 2)
    lin = d["qkv" if is_self else "q"]
    outlin = d["o"]
    prepare_projection(lin)
    prepare_projection(outlin)
    prepare_head_output(outlin)
    if "_attention_state" not in d:
        d["_attention_state"] = dict(
            x=allocate(h, (48, 768)),
            xs=allocate(h, 128 * 96),
            partial=allocate(h, 1, torch.float32),
            out=torch.empty_like(h),
            qkv=allocate(h, (3, 48, 1536) if is_self else (1,), torch.bfloat16),
            aq=allocate(h, (48, 768) if is_self else (32, 48, 32)),
            as_=allocate(h, 128 * 96),
        )
        t = d["_attention_state"]
        t["as"] = t.pop("as_")
        t["smids"] = torch.zeros(512, device=h.device, dtype=torch.int32)
        if is_self:
            t["indices"] = torch.arange(41, device=h.device, dtype=torch.int32)
    t = d["_attention_state"]
    scale, shift = self.current_modulation[0, j].chunk(2, 1)
    t.update(
        residual=h,
        scale=scale,
        shift=shift,
        qw=lin.mega_q,
        qws=lin.mega_s,
        qg=lin.global_scale,
        qb=lin.bias,
        ow=outlin.mega_q if is_self else outlin.attention_o_q,
        ows=outlin.mega_s if is_self else outlin.attention_o_s,
        og=outlin.global_scale,
        ob=outlin.bias,
    )
    if is_self:
        if "_self_qkv_vec" not in d:
            d["_self_qkv_vec"] = pack_self_vec(lin.mega_q, lin.mega_s, 96)
        t["qw"], t["qws"] = d["_self_qkv_vec"]
        if "_self_o_pack" not in d:
            d["_self_o_pack"] = pack_tile(outlin, 32)
        t["ow"], t["ows"] = d["_self_o_pack"]
    if not is_self:
        t.update(k=self.kv[j][0], v=self.kv[j][1], indices=self.attention_indices[j])
    if not is_self:
        if "_cross_q_pack" not in d:
            d["_cross_q_pack"] = pack_cross_qvec(lin, 2)
        t["qw"], t["qws"] = d["_cross_q_pack"]
        if "_o_tma" not in d:
            w = t["ow"].view(32, 1536, 2, 16)
            ix = (
                torch.arange(2, device=h.device)[None, None, :, None]
                ^ ((torch.arange(1536, device=h.device)[None, :, None, None] & 4) // 4)
            ).expand_as(w)
            w = w.gather(2, ix).reshape(4, 8, 48, 32, 32).permute(2, 1, 0, 3, 4).reshape(48, 8, 4096)
            scale = (
                t["ows"]
                .view(torch.uint8)
                .reshape(4, 8, 48, 32, 4)
                .permute(2, 1, 0, 3, 4)
                .reshape(48, 8, 512)
            )
            d["_o_tma"] = torch.cat((w, scale), dim=-1).contiguous()
        t["ow"] = d["_o_tma"]
    args = AArgs(
        *pointers(t, AFIELDS),
        41 if is_self else t["k"].shape[1],
        t["indices"].numel(),
        d["source"].norm1.norm.eps,
    )
    full = 1
    fn = alib.run_self if is_self else alib.run_cross
    checked(fn(args, full, torch.cuda.current_stream().cuda_stream))
    return t["out"]


def pack_self_vec(w, ws, p):
    # Each K slice supplies two eight-column tiles to a lane in a 32-column output group.
    h = torch.arange(p // 32, device=w.device)[:, None, None, None, None]
    v = torch.arange(2, device=w.device)[None, :, None, None, None]
    lane = torch.arange(32, device=w.device)[None, None, :, None, None]
    j = torch.arange(4, device=w.device)[None, None, None, :, None]
    row = h * 32 + v * 8 + lane // 4 + j // 2 * 16
    col = lane % 4 * 4 + (j % 2) * 16
    ix = row * 32 + col + torch.arange(4, device=w.device)
    si = h * 32 + v * 8 + lane[:, :, :8] * 4 // 4 + (j[:, :, :, :2] * 16)
    sx = (si * 4 + torch.arange(4, device=w.device)).reshape(-1)
    return (
        w.view(torch.uint8)
        .reshape(24, 48, p * 32)
        .transpose(0, 1)
        .index_select(2, ix.reshape(-1))
        .contiguous(),
        ws.view(torch.uint8).reshape(24, 48, p * 4).transpose(0, 1).index_select(2, sx).contiguous(),
    )


def pack_cross_qvec(lin, n):
    w = lin.mega_q.view(torch.uint8).view(24, 32, 6, 8, 32)
    ws = lin.mega_s.view(torch.uint8).view(24, 32, 6, 8, 4)
    tid = torch.arange(32, device=w.device)[:, None, None]
    j = torch.arange(2, device=w.device)[None, :, None]
    ix = (tid // 4 * 32 + tid % 4 * 4 + j * 16 + torch.arange(4, device=w.device)).reshape(-1)
    q = (
        w.flatten(3)
        .index_select(-1, ix)
        .reshape(24, 32, n, 6 // n, 32, 8)
        .permute(1, 3, 0, 4, 2, 5)
        .contiguous()
    )
    ss = ws.reshape(24, 32, n, 6 // n, 8, 4).permute(1, 3, 0, 4, 2, 5).contiguous()
    return q, ss


def pack_tile(lin, p):
    w = lin.mega_q.view(torch.uint8).view(24, -1, p, 2, 16)
    ix = (
        torch.arange(2, device=w.device)[None, None, None, :, None]
        ^ ((torch.arange(p, device=w.device)[None, None, :, None, None] & 4) // 4)
    ).expand_as(w)
    ww = w.gather(3, ix).permute(1, 0, 2, 3, 4).contiguous()
    ss = lin.mega_s.view(torch.uint8).view(24, -1, p, 4).permute(1, 0, 2, 3).contiguous()
    return ww, ss
