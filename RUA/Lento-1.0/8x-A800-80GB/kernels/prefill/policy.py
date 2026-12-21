"""Choose kernels for an existing graph. Never change the runtime's row count."""
import json
from .paths import SOURCE

_CONFIG = json.loads((SOURCE / "lento.json").read_text())


def supported(key, observer):
    if not isinstance(key, tuple) or len(key) < 2:
        return False
    if key[0] not in (("turn",) if observer else ("text", "rolling")):
        return False
    rows = key[1]
    if not isinstance(rows, int) or (not observer and len(key) != 2):
        return False
    if observer:
        return (
            len(key) == 3
            and key[2] == 4
            and rows in (1536, 1792, 2048, 2304, 2560, 2816, 3072, 4096, 8192)
        )
    if key[0] == "text":
        return rows in (3328, 3584, 3840, 4096)
    return 512 <= rows <= 56832 and rows % 256 == 0


def schedule(rows, observer):
    cfg = dict(_CONFIG["base"])
    cfg.update(_CONFIG["overrides"].get(str(rows), {}))
    if rows > 40960:
        cfg["pack"] = "U"
    if not observer:
        cfg.setdefault("fa", 2 if rows <= 1024 else 1 if rows <= 2304 else 3)
    return cfg


def tile_sizes(n, tile):
    count, tail = divmod(n, tile)
    # A 512-row up projection can select a different BF16 accumulation
    # path on A800. Fold those rows into the first 1536-row tile.
    if count and tail == 256:
        return [tile] * (count - 1) + [tile + tail]
    if count and tail == 512:
        if tile == 1536:
            return [2048] + [tile] * (count - 1)
        if tile == 1280:
            return [tile] * (count - 1) + [1024, 768]
    return [tile] * count + ([tail] if tail else [])


def reduction_bounds(starts, tile):
    """Rebalance TP work across the MLP without changing GEMM shapes."""
    proj, down = starts.copy(), starts.copy()
    paired = len(starts) - 3
    if tile != 1536 or paired <= 0:
        return proj, down
    # The first and final MLP products overlap single reductions. Give
    # those reductions extra rows to shorten the paired ones in between.
    # The first projection and final product retain their own boundaries.
    # At a 1536-row start, put the same amount of extra work on
    # each single reduction. The two shifts total one MLP tile.
    ahead, behind = (1536, 1024) if starts[1] == 2048 else (768, 768)
    ahead = min(ahead, starts[-1] - starts[-2] - 64)
    behind = min(behind, starts[1] - 64)
    for i in range(paired):
        proj[i + 2] += 64 * round((ahead // 64) * (paired - i) / paired)
        down[i + 1] -= 64 * round((behind // 64) * (i + 1) / paired)
    return proj, down
