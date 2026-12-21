"""Per-observation device storage shared by FastSeg, Planner and Molmo."""

import time
from types import SimpleNamespace
import numpy as np
from run import torch, ground_prompt, pixel


class Shared:
    """The latest completed segmentation owns RGB until the next observation."""

    @torch.inference_mode()
    def __init__(self, seg, grounder):
        self.seg = seg
        self.g = g = grounder
        self.r = r = g.ranks[0]
        self.a = a = g.roots["grounder"][0]
        self.clear()
        if not hasattr(g, "prefix_views"):
            with r.active():
                g.original = a["tokens"][: g.end].cpu().numpy().copy()
                g.prefix_views = torch.empty(
                    (2, 36, 2, g.end, 8, 128), device=6, dtype=g.kv.dtype
                )
                for i in range(2):

                    def encode_prefix(i=i):
                        g._image_prefix(r, a, g._vision(a))
                        g.prefix_views[i].copy_(g.kv[:, :, : g.end])

                    r.capture(("frame", i), encode_prefix, None)

                def suffix():
                    if not r.capturing:
                        r.state[2] = g.length
                    return g._text_suffix(r, a)

                r.capture("query", suffix, 0)
                g.roots["query"] = [dict(a, resident=True)]

    def clear(self):
        self.records = []
        self._reset_views()

    def _reset_views(self):
        self.oid = None
        self.frames = []
        self.gpu = []
        self.encoded_views = set()

    @torch.inference_mode()
    def perceive(self, frames, *, device_map=None):
        self._reset_views()
        t = time.perf_counter()
        result = self.seg.perceive(frames) if device_map is None else device_map(frames)
        session = self.seg.adapter._device_session
        if (
            session is not None
            and result[1].get("runtime") == "naivert"
            and len(frames) == 2
        ):
            self.oid = frames[0].observation_id
            assert all(f.observation_id == self.oid for f in frames)
            self.frames = list(frames)
            self.gpu = (
                session.owned["input"][256 : 256 + 2 * 512 * 512 * 3]
                .view(2, 512, 512, 3)
                .unbind()
            )
        self.records.append(
            dict(kind="map", id=self.oid, ms=1000 * (time.perf_counter() - t))
        )
        return result

    def views(self, images):
        if not self.oid or len(images) != len(self.frames):
            return None
        for im, f in zip(images, self.frames):
            if (
                im.meta.get("observation_id") != self.oid
                or im.meta.get("camera") != f.camera
            ):
                return None
        return self.gpu

    @torch.inference_mode()
    def publish_replan(self, images, pics):
        """Bind a fresh pair from an interrupted motion without changing the map."""
        if len(images) != 2 or len(pics) != 2:
            return None
        oid = images[0].meta.get("observation_id")
        if not oid or any(im.meta.get("observation_id") != oid for im in images):
            return None
        if [im.meta.get("camera") for im in images] != ["agentview", "wrist"]:
            return None
        rgb = np.stack([np.asarray(pic) for pic in pics])
        if rgb.shape != (2, 512, 512, 3) or rgb.dtype != np.uint8:
            return None
        # This pair bypassed segmentation. Give it independent storage and
        # fence outstanding reads before reusing any CUDA allocations.
        self.r.stream.synchronize()
        self.gpu = torch.from_numpy(rgb).to(7).unbind()
        self.frames = [
            SimpleNamespace(camera=im.meta["camera"], rgb=view)
            for im, view in zip(images, rgb)
        ]
        self.oid = oid
        self.encoded_views.clear()
        self.records.append(dict(kind="replan", id=oid))
        return self.gpu

    @torch.inference_mode()
    def ground_surface(self, rgb, query):
        start = time.perf_counter()
        g = self.g
        camera = getattr(self, "fixed_camera", None)
        same = camera.same if camera else np.array_equal
        idx = next(
            (i for i, f in enumerate(self.frames) if rgb is f.rgb or same(rgb, f.rgb)), None
        )
        hit = idx in self.encoded_views
        if idx is None:
            result = g.ground_surface(rgb, query)
        else:
            ids = camera.query(query) if camera else g._layout(512, 512, ground_prompt(query))[0]
            if len(ids) > g.length or not np.array_equal(ids[: g.end], g.original):
                raise ValueError("Molmo query outside the compiled image layout")
            with self.r.active():
                self.a["tokens"][: len(ids)].copy_(torch.from_numpy(ids))
                if hit:
                    if camera:
                        camera.restore(self, idx)
                    else:
                        g.kv[:, :, : g.end].copy_(g.prefix_views[idx])
                else:
                    # Run only the requested view. Its prefix stays in g.kv
                    # for this query and is saved by the graph for later hits.
                    self.a["rgb"].copy_(self.gpu[idx], non_blocking=True)
                    self.r.launch(("frame", idx))
                out = g.run("query", len(ids), 28, True)
                self.encoded_views.add(idx)
            ans = g.tok.decode(out)
            try:
                xy = pixel(ans)
            except ValueError:
                xy = None
            result = SimpleNamespace(
                found=xy is not None, point_xy=xy, image_size=(512, 512), raw_text=ans
            )
        self.records.append(
            dict(
                kind="ground",
                id=self.oid,
                camera_index=idx,
                prefix_hit=hit,
                query=query,
                answer=result.raw_text,
                ms=(time.perf_counter() - start) * 1000,
            )
        )
        return result
