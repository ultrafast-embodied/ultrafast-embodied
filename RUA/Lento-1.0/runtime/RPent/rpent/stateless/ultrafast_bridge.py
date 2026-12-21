"""Optional local LIBERO RGB-D and speculative text transport. No CUDA in RPent."""

import http.client
import json
import time
import uuid

import numpy as np

from components.tools.lento.semantic_map import SemanticMap
from rpent.stateless.contracts import (
    PYTHON_TOOL_DESCRIPTION,
    PYTHON_TOOL_NAME,
    PYTHON_TOOL_SCHEMA,
)


def request(operation, meta, buffers=()):
    header = json.dumps(meta, allow_nan=False).encode() + b"\n"
    chunks = [header, *(memoryview(np.ascontiguousarray(x)).cast("B") for x in buffers)]
    conn = http.client.HTTPConnection("127.0.0.1", 26793, timeout=90)
    try:
        conn.putrequest("POST", "/internal/" + operation)
        conn.putheader("Content-Length", str(sum(map(len, chunks))))
        conn.endheaders()
        for chunk in chunks:
            conn.send(chunk)
        response = conn.getresponse()
        result = json.loads(response.read())
        if response.status != 200:
            raise RuntimeError(f"{operation} failed: {result}")
        return result
    finally:
        conn.close()


class RemoteCloud:
    """Keep calibration and depth so a cancelled or stale frame can be reprojected."""

    def __init__(self, depth, k, transform):
        if depth.shape != (512, 512) or depth.dtype != np.float32:
            raise ValueError("Expected 512px float32 depth")
        self.depth = depth
        self.meta = dict(
            key=uuid.uuid4().hex, k=k.tolist(), transform=transform.tolist()
        )

    def locate_target(self, row, col, offset):
        args = dict(cloud=self.meta, row=row, col=col, offset=offset)
        result = request("target", args)
        if result.get("missing"):
            result = request("target", args, (self.depth,))
        if not result["valid"]:
            return np.full(3, np.nan), None
        return np.array(result["point"]), result["target"]


class RemoteMap(SemanticMap):
    """Expose the official view while the per-episode association table lives on GPU 7."""

    def __init__(self):
        super().__init__(None)
        self.geometry = self

    project = staticmethod(RemoteCloud)

    def refresh(self, observation):
        obs = observation
        if (self.episode_id, self.observation_id) == (
            obs.episode_id,
            obs.observation_id,
        ):
            return self.view()
        start = time.perf_counter()
        if tuple(f.camera for f in obs.frames) != ("agentview", "wrist"):
            raise ValueError("Expected LIBERO agentview and wrist")
        meta = dict(
            episode=obs.episode_id,
            oid=obs.observation_id,
            clouds=[f.world_xyz.meta for f in obs.frames],
            minimum=self.min_mask_pixels,
            capture_s=obs.capture_s,
        )
        buffers = [a for f in obs.frames for a in (f.rgb, f.depth_meters)]
        # Observer images are encoded on demand when the action receipt exists.
        from rpent.stateless import gap_frames
        gap_frames.start(obs)
        result = request("map", meta, buffers)
        if result["observation_id"] != obs.observation_id:
            raise RuntimeError("Mismatched map response")
        obs._gap_token = result.pop("_gap_token", None)
        self.objects = {o["id"]: o for o in result["objects"]}
        self.relations = result["relations"]
        self.episode_id, self.observation_id = obs.episode_id, obs.observation_id
        self.refresh_count = result["refresh_count"]
        self.last_timing = result["timing"]
        self.last_timing["refresh_s"] = time.perf_counter() - start
        self.last_timing["capture_plus_refresh_s"] = (
            obs.capture_s + self.last_timing["refresh_s"]
        )
        return self.view()


def preview_turn(turn, system_prompt, user_text, images):
    if len(images) != 2:
        return
    parts = [dict(type="text", text=user_text)]
    for image in images:
        if image.label:
            parts.append(dict(type="text", text=image.label))
        parts.append(dict(type="image"))
    messages = [
        dict(role="system", content=system_prompt),
        dict(role="user", content=parts),
    ]
    tools = [
        dict(
            type="function",
            function=dict(
                name=PYTHON_TOOL_NAME,
                description=PYTHON_TOOL_DESCRIPTION,
                parameters=PYTHON_TOOL_SCHEMA,
            ),
        )
    ]
    request("preview", dict(turn=turn, messages=messages, tools=tools))
