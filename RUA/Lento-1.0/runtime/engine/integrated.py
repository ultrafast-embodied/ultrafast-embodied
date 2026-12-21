"""Local extensions for one RPent LIBERO rollout, owned by the TP8 service."""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import torch

from components.tools.lento.semantic_map import SemanticMap
from geometry import CAMERAS, Geometry

PIXELS = 512 * 512


def decode_frames(meta, data):
    if len(data) != 2 * 7 * PIXELS or len(meta["clouds"]) != 2:
        raise ValueError("Expected two 512px RGB-D frames")
    for i, camera in enumerate(CAMERAS):
        offset = i * 7 * PIXELS
        rgb = np.frombuffer(data, np.uint8, PIXELS * 3, offset).reshape(512, 512, 3)
        depth = np.frombuffer(data, np.float32, PIXELS, offset + PIXELS * 3).reshape(
            512, 512
        )
        yield camera, meta["clouds"][i], rgb, depth


class Integrated:
    def __init__(self, rt, stack):
        self.rt = rt
        self.geometry = Geometry(rt.seg.adapter._device_session)
        self.owner = SemanticMap(rt.shared)
        self.clouds = {}
        self.view_pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        rt.rolling.warm_chunk()
        self.pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        self.pending = None

    def finish_preview(self):
        if self.pending is not None:
            self.pending.result()
            self.pending = None

    def _preview(self, meta):
        start = time.perf_counter()
        if self.rt.recorder is not None:
            self.rt.recorder.preview(start, meta)
        with self.rt.model.lock:
            self.rt.rolling.preview_text(meta["messages"], meta["tools"])
            preview = self.rt.rolling.preview
            self.rt.record(
                "preview",
                start,
                turn=meta["turn"],
                rows=preview[-1]["rows"] if preview else 0,
            )

    def project(self, info, depth):
        k = np.asarray(info["k"], dtype=np.float64).reshape(3, 3)
        transform = np.asarray(info["transform"], dtype=np.float64).reshape(4, 4)
        return self.geometry.project(depth, k, transform)

    def verify_initial(self, obs, meta, result):
        # One extra, untimed pre-episode inference on the identical RGB-D boundary.
        from robots.libero.lento.observation import backproject_depth_to_world

        start = time.perf_counter()
        frames = []
        errors = []
        for frame, info in zip(obs.frames, meta["clouds"], strict=True):
            xyz = backproject_depth_to_world(
                frame.depth_meters, np.array(info["k"]), np.array(info["transform"])
            )
            device = frame.world_xyz.xyz.cpu().numpy()
            np.testing.assert_allclose(device, xyz, rtol=0, atol=2e-12)
            errors.append(float(np.nanmax(np.abs(device - xyz))))
            frames.append(SimpleNamespace(**(vars(frame) | {"world_xyz": xyz})))
        reference = SemanticMap(self.rt.seg, min_mask_pixels=self.owner.min_mask_pixels)
        view = reference.refresh(SimpleNamespace(**(vars(obs) | {"frames": frames})))

        def check(a, b):
            if isinstance(a, dict):
                if a.keys() != b.keys():
                    raise ValueError("Map keys differ")
                for k in a:
                    check(a[k], b[k])
            elif isinstance(a, list):
                for left, right in zip(a, b, strict=True):
                    check(left, right)
            elif isinstance(a, float):
                if not abs(a - b) <= 2e-12:
                    raise ValueError(f"Map values differ: {a} vs {b}")
            elif a != b:
                raise ValueError(f"Map fields differ: {a} vs {b}")

        check(
            {k: v for k, v in view.items() if k != "timing"},
            {k: v for k, v in result.items() if k != "timing"},
        )
        self.rt.record(
            "verify_initial",
            start,
            objects=len(view["objects"]),
            relations=len(view["relations"]),
            max_error_m=max(errors),
        )

    def refresh(self, meta, data):
        start = time.perf_counter()
        owner = self.owner
        if meta["episode"] == owner.episode_id and meta["oid"] == owner.observation_id:
            return owner.view()
        frames, clouds = [], {}
        for camera, info, rgb, depth in decode_frames(meta, data):
            cloud = self.project(info, depth)
            clouds[info["key"]] = cloud
            frames.append(
                SimpleNamespace(
                    camera=camera,
                    observation_id=meta["oid"],
                    rgb=rgb,
                    depth_meters=depth,
                    world_xyz=cloud,
                )
            )
        obs = SimpleNamespace(
            episode_id=meta["episode"],
            observation_id=meta["oid"],
            frames=frames,
            capture_s=meta["capture_s"],
        )
        if obs.episode_id != owner.episode_id:
            owner.refresh_count = 0
        owner.min_mask_pixels = int(meta["minimum"])
        from gap_cache import observer_pair
        prep = self.view_pool.submit(observer_pair, tuple(f.rgb for f in frames))
        result = self.geometry.refresh(owner, obs)
        self.clouds = clouds
        if owner.refresh_count == 1 and os.getenv("VERIFY_INITIAL_MAP") == "1":
            self.verify_initial(obs, meta, result)
        self.rt.record(
            "segmenter",
            start,
            backend="gpu_map",
            oid=obs.observation_id,
            objects=len(owner.objects),
            relations=len(owner.relations),
            association_ms=owner.last_timing["device_association_s"] * 1000,
        )
        from gap_cache import FRAMES
        token = FRAMES.publish(obs.episode_id, obs.observation_id, frames, prep)
        return dict(result, _gap_token=token)

    def target(self, meta, data):
        start = time.perf_counter()
        info = meta["cloud"]
        cloud = self.clouds.get(info["key"])
        resident = cloud is not None
        if not resident:
            if not len(data):
                return {"missing": True}
            if len(data) != 4 * PIXELS:
                raise ValueError("Unexpected depth buffer size")
            cloud = self.project(
                info, np.frombuffer(data, np.float32).reshape(512, 512)
            )
        point, target = cloud.locate_target(
            int(meta["row"]), int(meta["col"]), meta["offset"]
        )
        self.rt.record(
            "target", start, resident=resident, offset=meta["offset"] is not None
        )
        if not np.isfinite(point).all():
            return {"valid": False}
        return dict(valid=True, point=point.tolist(), target=target)

    def dispatch(self, op, raw):
        end = raw.index(b"\n")
        meta = json.loads(raw[:end])
        data = memoryview(raw)[end + 1 :]
        if op == "preview":
            self.finish_preview()
            self.pending = self.pool.submit(self._preview, meta)
            return {}
        with self.rt.model.lock, torch.cuda.device(7):
            if op == "map":
                return self.refresh(meta, data)
            if op == "target":
                return self.target(meta, data)
        raise ValueError("Unknown local operation")
