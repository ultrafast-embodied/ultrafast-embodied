"""LIBERO-10 geometry on the FastSeg stream, with RPent-compatible summaries."""

import ctypes as C
import time

import numpy as np
import torch

PTR = C.c_void_p
CAMERAS = ("agentview", "wrist")
LIMIT = 64
PROPOSALS = 200
WIDTH = 22


def ptr(tensor):
    return PTR(tensor.data_ptr())


class Cloud:
    """Storage belongs to one camera observation, never the latest RGB slot."""

    def __init__(self, geometry, xyz):
        self.geometry = geometry
        self.xyz = xyz

    def locate_target(self, row, col, offset):
        return self.geometry.locate(self.xyz, row, col, offset)


class Geometry:
    """One episode and one serialized LIBERO control loop per instance."""

    def __init__(self, session):
        if session is None or session.device.index != 7:
            raise ValueError("GPU_MAP needs the GPU 7 FastSeg device session")
        self.s = session
        self.starts = torch.cuda.Event(enable_timing=True)
        self.ends = torch.cuda.Event(enable_timing=True)
        self.records = []
        with torch.cuda.stream(session.stream):
            self.depth = torch.empty((512, 512), dtype=torch.float32, device=session.device)
            self.table = torch.empty(
                (1 + LIMIT + 2 * PROPOSALS, WIDTH),
                dtype=torch.float64,
                device=session.device,
            )
            self.summary = torch.empty(
                (1 + LIMIT, WIDTH), dtype=torch.float64, pin_memory=True
            )
            self.target = torch.empty(6, dtype=torch.float64, pin_memory=True)

    @torch.inference_mode()
    def project(self, depth, k, extrinsic):
        """Calibration and depth range are checked by RPent before entering here."""
        if depth.shape != (512, 512) or depth.dtype != np.float32:
            raise ValueError("Expected top-down 512x512 float32 depth")
        params = (C.c_double * 16)(
            k[0, 0], k[1, 1], k[0, 2], k[1, 2], *extrinsic[:3].ravel()
        )
        s = self.s
        with torch.cuda.stream(s.stream):
            xyz = torch.empty((512, 512, 3), dtype=torch.float64, device=s.device)
            self.depth.copy_(torch.from_numpy(depth), non_blocking=True)
            s._check(s.lib.project_depth(s.ptr, ptr(self.depth), params, ptr(xyz)))
        return Cloud(self, xyz)

    @torch.inference_mode()
    def locate(self, xyz, row, col, offset):
        """Return just the surface point and the target for the CPU controller."""
        if not (0 <= row < 512 and 0 <= col < 512):
            raise ValueError("pixel outside source image")
        start = time.perf_counter()
        offset = (0, 0, 0) if offset is None else offset
        dx, dy, dz = map(C.c_double, offset)
        s = self.s
        with torch.cuda.stream(s.stream):
            s._check(
                s.lib.locate_target(
                    s.ptr, ptr(xyz), row * 512 + col, dx, dy, dz, ptr(self.target)
                )
            )
            s.stream.synchronize()
        point, target = self.target.numpy().reshape(2, 3).copy()
        self.records.append(
            dict(kind="target", ms=1000 * (time.perf_counter() - start))
        )
        return point, target.tolist()

    def _submit(self, frames):
        if tuple(f.camera for f in frames) != CAMERAS or any(
            f.world_xyz.geometry is not self for f in frames
        ):
            raise ValueError("Expected two camera clouds from this episode")
        s = self.s
        left, right = (ptr(f.world_xyz.xyz) for f in frames)

        def update():
            self.starts.record(s.stream)
            s._check(
                s.lib.update_map(
                    s.argptr, s.ptr, left, right, self.minimum, ptr(self.table)
                )
            )
            self.summary.copy_(self.table[: LIMIT + 1], non_blocking=True)
            self.ends.record(s.stream)

        # Invalid depth is encoded as zero by the calibrated capture path.
        total, launches, counts = s._submit(
            [(f.rgb, f.depth_meters > 0) for f in frames], map_update=update
        )
        return None, dict(
            runtime="naivert",
            committed=total,
            device_launches=launches,
            detected=counts,
        )

    @torch.inference_mode()
    def refresh(self, owner, obs):
        if (
            owner.episode_id == obs.episode_id
            and owner.observation_id == obs.observation_id
        ):
            return owner.view()
        if owner.max_instances != LIMIT or owner.archive_dir is not None:
            raise ValueError("Device map expects RPent default capacity and no archive")
        start = time.perf_counter()
        if owner.episode_id != obs.episode_id:
            with torch.cuda.stream(self.s.stream):
                self.table.zero_()
                self.table[0, 1].fill_(1)
            owner.objects = {}
            owner.episode_id = obs.episode_id
        self.minimum = int(owner.min_mask_pixels)
        _, stats = owner.frontend.perceive(obs.frames, device_map=self._submit)
        ready = time.perf_counter()
        device_s = self.starts.elapsed_time(self.ends) / 1000
        self._publish(owner, obs.observation_id)
        end = time.perf_counter()
        owner.refresh_count += 1
        owner.observation_id = obs.observation_id
        owner.last_timing = dict(
            frontend_s=ready - start - device_s,
            association_s=end - ready + device_s,
            device_association_s=device_s,
            archive_s=0.0,
            refresh_s=end - start,
            capture_s=obs.capture_s,
            capture_plus_refresh_s=obs.capture_s + end - start,
            frontend=stats,
        )
        return owner.view()

    def _publish(self, owner, oid):
        """Build the public Python view from a bounded device summary, never masks."""
        summary = self.summary.numpy()
        n, owner.next_id = map(int, summary[0, :2])
        if not 0 <= n <= LIMIT:
            raise RuntimeError("Invalid device object count")
        rows = summary[1 : n + 1]
        objects, edges = {}, {}
        tied = False
        for i, row in enumerate(rows):
            key = f"obj_{int(row[12]):04d}"
            seen = int(row[14])
            views = dict(owner.objects.get(key, {}).get("views", {}))
            for camera, name in enumerate(CAMERAS):
                if seen & (1 << camera):
                    sector = int(row[15 + camera])
                    views[name] = dict(
                        observation_id=oid,
                        image_sector=dict(
                            horizontal=("left", "center", "right")[sector % 3],
                            vertical=("upper", "middle", "lower")[sector // 3],
                            reference_frame="image_pixels_not_world_axes",
                            method="mask_median_equal_image_thirds",
                        ),
                    )
            objects[key] = dict(
                id=key,
                category=self.s.vocab[int(row[13])],
                status="observed" if seen else "historical",
                identity_verified=False,
                label_verified=False,
                center_world_m=row[:3].tolist(),
                bounds_world_m=[row[6:9].tolist(), row[9:12].tolist()],
                mean_rgb=row[3:6].tolist(),
                observation_id=oid if seen else owner.objects[key]["observation_id"],
                views={
                    name: dict(v, fresh=v["observation_id"] == oid)
                    for name, v in views.items()
                },
            )
            if seen:
                tied |= bool(row[21])
                for slot in range(2):
                    j = int(row[17 + slot])
                    if j >= 0:
                        edges[min(i, j), max(i, j)] = int(row[19 + slot]) * (
                            1 if i < j else -1
                        )
        owner.objects = objects
        if tied:
            # Preserve the installed NumPy argsort's exact tie-breaking policy.
            owner.relations = owner._relations()
            return
        keys = list(objects)
        owner.relations = []
        for (i, j), above in sorted(edges.items()):
            owner.relations.append(
                dict(
                    source=keys[i],
                    target=keys[j],
                    relation="near",
                    delta_world_m=(rows[j, :3] - rows[i, :3]).tolist(),
                    estimated=True,
                    basis="visible surface centroids, not object containment or task success",
                )
            )
            if above:
                upper, lower = (i, j) if above > 0 else (j, i)
                owner.relations.append(
                    dict(
                        source=keys[upper],
                        target=keys[lower],
                        relation="above",
                        estimated=True,
                    )
                )
