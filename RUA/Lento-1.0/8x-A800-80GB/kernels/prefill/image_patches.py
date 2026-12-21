"""Preserve ATen interpolation and projection, specialize crop packing and two-layer gather."""
from .paths import LIB
import ctypes, torch, os
import torch.nn.functional as F
from ruainfer.models.ultrafast.graphs import ptr


def install(p, cfg):
    r = p.ranks[0]
    api = ctypes.CDLL(os.path.join(LIB, "mpatch20.so"))

    def crops(a):
        rgb = a["rgb"]
        assert tuple(a["shape"]) == (2, 2, 644, 644)
        assert (
            rgb.shape == (512, 512, 3)
            and rgb.is_contiguous()
            and rgb.dtype == torch.uint8
        )
        image = torch.empty((1, 3, 512, 512), device=6, dtype=torch.float32)
        r.check(api.color20(ptr(rgb), ptr(image), r.handle))
        full = F.interpolate(image, (644, 644), mode="bilinear", align_corners=False)
        overview = F.interpolate(
            image, (378, 378), mode="bilinear", align_corners=False
        )
        assert full.is_contiguous() and overview.is_contiguous()
        y = torch.empty((5, 729, 588), device=6, dtype=torch.bfloat16)
        r.check(api.crop20(ptr(overview), ptr(full), ptr(y), cfg["crop20"], r.handle))
        return y

    def pool(a, layers, outputs):
        x, y = (outputs[j] for j in layers)
        ids = a["indices"]
        mask = a["valid"]
        assert all(
            t.shape == (5, 729, 1152)
            and t.is_contiguous()
            and t.dtype == torch.bfloat16
            for t in (x, y)
        )
        assert (
            ids.shape == mask.shape
            and ids.dtype == torch.long
            and mask.dtype == torch.bool
        )
        assert all(t.is_contiguous() and t.device.index == 6 for t in (ids, mask, x, y))
        if not r.capturing and not torch.cuda.is_current_stream_capturing():
            assert 0 <= int(ids.min()) and int(ids.max()) < 3645
        z = x.new_empty(*ids.shape, 2304)
        r.check(
            api.gather20(
                ptr(x), ptr(y), ptr(ids), ptr(mask), ptr(z), ids.numel(), r.handle
            )
        )
        return z

    p._pack_crops = crops
    p._pool_patches = pool
