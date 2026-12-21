import numpy as np
import torch


def compress(table):
    raw = table.view(torch.uint8).cpu().numpy().reshape(-1, 8).copy()
    rows = raw.copy()
    # Positive infinity is the only non-adjacent code in these groups.
    rows[0x7C00 // 8, 0] = rows[0x7C00 // 8, 1]
    lo = rows.min(axis=1)
    high = rows != lo[:, None]
    mask = np.packbits(high, axis=1, bitorder="little")[:, 0]
    packed = (lo.astype(np.uint16) << 8) | mask.astype(np.uint16)
    out = ((packed[:, None] >> 8) + ((packed[:, None] >> np.arange(8)) & 1)).astype(np.uint8)
    out[0x7C00 // 8, 0] ^= 128
    assert np.array_equal(raw, out)
    return torch.from_numpy(packed.view(np.uint8)).to(table.device)
