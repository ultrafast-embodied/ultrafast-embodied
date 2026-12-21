"""Exact FP16-domain GELU+FP8 conversion table; no input-dependent caching."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def make_table(S, TABLE, TANH: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = i.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    if TANH:
        z = 0.5 * v * (1.0 + libdevice.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)))
    else:
        z = v * 0.5 * (1.0 + libdevice.erf(v * 0.7071067811865476))
    z = z.to(tl.float16).to(tl.float32)
    q = tl.minimum(tl.maximum(tl.div_rn(z, tl.load(S)), -448.0), 448.0).to(tl.float8e4nv)
    tl.store(TABLE + i, q)
