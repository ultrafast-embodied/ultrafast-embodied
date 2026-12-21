# Copyright 2026 The RUAInfer Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pure role-based RPC data schemas for RUAInfer Protocol v1.

All pixel coordinates follow the unified convention:
- ``point_xy = [x, y]`` (i.e. ``[col, row]``)
- ``box_xyxy = [x1, y1, x2, y2]``
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np


def _normalize_point(point: Any) -> list[float] | None:
    if point is None:
        return None
    if isinstance(point, np.ndarray):
        point = point.tolist()
    if len(point) != 2:
        raise ValueError(f"point_xy must have 2 elements [x, y], got {point!r}")
    return [float(point[0]), float(point[1])]


def _normalize_box(box: Any) -> list[float] | None:
    if box is None:
        return None
    if isinstance(box, np.ndarray):
        box = box.tolist()
    if len(box) != 4:
        raise ValueError(f"box_xyxy must have 4 elements [x1, y1, x2, y2], got {box!r}")
    return [float(box[0]), float(box[1]), float(box[2]), float(box[3])]


@dataclass
class GroundResult:
    """Result returned by ``grounder.ground``."""

    found: bool
    point_xy: list[float] | None = None
    points_xy: list[list[float]] = field(default_factory=list)
    box_xyxy: list[float] | None = None
    confidence: float = 0.0
    raw_text: str = ""
    latency_ms: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.point_xy = _normalize_point(self.point_xy)
        self.points_xy = [
            pt for pt in (_normalize_point(p) for p in self.points_xy) if pt is not None
        ]
        self.box_xyxy = _normalize_box(self.box_xyxy)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a wire-compatible dictionary."""
        return {
            "found": bool(self.found),
            "point_xy": list(self.point_xy) if self.point_xy is not None else None,
            "points_xy": [list(p) for p in self.points_xy],
            "box_xyxy": list(self.box_xyxy) if self.box_xyxy is not None else None,
            "confidence": float(self.confidence),
            "raw_text": self.raw_text,
            "latency_ms": float(self.latency_ms),
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GroundResult:
        """Deserialize from a dictionary."""
        conf = data.get("confidence", data.get("score", 0.0))
        raw_text = data.get("raw_text", data.get("answer", ""))
        return cls(
            found=bool(data.get("found", False)),
            point_xy=data.get("point_xy"),
            points_xy=list(data.get("points_xy", [])),
            box_xyxy=data.get("box_xyxy"),
            confidence=float(conf) if conf is not None else 0.0,
            raw_text=str(raw_text) if raw_text is not None else "",
            latency_ms=float(data.get("latency_ms", 0.0)),
            extra=dict(data.get("extra", {})),
        )


@dataclass
class VerifyResult:
    """Result returned by ``grounder.verify``."""

    match: bool
    confidence: float = 0.0
    point_xy: list[float] | None = None
    reason: str = ""
    latency_ms: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.point_xy = _normalize_point(self.point_xy)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a wire-compatible dictionary."""
        return {
            "match": bool(self.match),
            "confidence": float(self.confidence),
            "point_xy": list(self.point_xy) if self.point_xy is not None else None,
            "reason": self.reason,
            "latency_ms": float(self.latency_ms),
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VerifyResult:
        """Deserialize from a dictionary."""
        match_raw = data.get("match", data.get("verified", False))
        conf = data.get("confidence", 0.0)
        reason = data.get("reason", data.get("answer", ""))
        return cls(
            match=bool(match_raw),
            confidence=float(conf) if conf is not None else 0.0,
            point_xy=data.get("point_xy"),
            reason=str(reason) if reason is not None else "",
            latency_ms=float(data.get("latency_ms", 0.0)),
            extra=dict(data.get("extra", {})),
        )


@dataclass
class PerceiveFrame:
    """Single camera observation frame sent to ``segmenter.perceive``."""

    camera_id: str
    image: np.ndarray | Any | None = None
    depth: np.ndarray | None = None
    intrinsics: dict[str, Any] | None = None
    pose: list[float] | None = None
    timestamp_s: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)
    frame_ref: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a wire-compatible dictionary without duplicating arrays."""
        shm_uri = getattr(self.image, "shm_uri", None)
        wire_ref = self.frame_ref or (str(shm_uri) if shm_uri else None)
        wire_image = None if wire_ref is not None and shm_uri else self.image
        payload: dict[str, Any] = {
            "camera_id": self.camera_id,
            "image": wire_image,
            "depth": self.depth,
            "intrinsics": dict(self.intrinsics)
            if self.intrinsics is not None
            else None,
            "pose": [float(v) for v in self.pose] if self.pose is not None else None,
            "timestamp_s": float(self.timestamp_s),
            "extra": dict(self.extra),
        }
        if wire_ref is not None:
            payload["frame_ref"] = wire_ref
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PerceiveFrame:
        """Deserialize from a dictionary."""
        intrinsics = data.get("intrinsics")
        pose = data.get("pose")
        frame_ref = data.get("frame_ref")
        image = data.get("image", data.get("rgb"))
        if image is None and frame_ref is None:
            raise KeyError("image")
        if (
            image is not None
            and not isinstance(image, (np.ndarray, str))
            and getattr(image, "shm_uri", None) is None
        ):
            image = np.asarray(image)
        depth = data.get("depth", data.get("valid_depth"))
        if depth is not None and not isinstance(depth, np.ndarray):
            depth = np.asarray(depth)
        camera_id = data.get("camera_id", data.get("camera", ""))
        return cls(
            camera_id=str(camera_id),
            image=image,
            depth=depth,
            intrinsics=dict(intrinsics) if intrinsics is not None else None,
            pose=[float(v) for v in pose] if pose is not None else None,
            timestamp_s=float(data.get("timestamp_s", 0.0)),
            extra=dict(data.get("extra", {})),
            frame_ref=str(frame_ref) if frame_ref is not None else None,
        )


@dataclass
class PerceiveResult:
    """Result returned by ``segmenter.perceive``."""

    observation_id: str
    frames: list[list[dict[str, Any]]] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    masks: np.ndarray | None = None
    boxes_xyxy: list[list[float]] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    embeddings: np.ndarray | None = None
    camera_ids: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.boxes_xyxy = [
            box
            for box in (_normalize_box(b) for b in self.boxes_xyxy)
            if box is not None
        ]

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a wire-compatible dictionary."""
        return {
            "observation_id": self.observation_id,
            "frames": [list(cam_regions) for cam_regions in self.frames],
            "stats": dict(self.stats),
            "masks": self.masks,
            "boxes_xyxy": [list(b) for b in self.boxes_xyxy],
            "scores": [float(s) for s in self.scores],
            "labels": [str(label) for label in self.labels],
            "embeddings": self.embeddings,
            "camera_ids": [str(c) for c in self.camera_ids],
            "latency_ms": float(self.latency_ms),
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PerceiveResult:
        """Deserialize from a dictionary."""
        masks = data.get("masks")
        if masks is not None and not isinstance(masks, np.ndarray):
            masks = np.asarray(masks)
        embeddings = data.get("embeddings")
        if embeddings is not None and not isinstance(embeddings, np.ndarray):
            embeddings = np.asarray(embeddings)
        frames_raw = data.get("frames", [])
        frames = [list(cam) for cam in frames_raw] if frames_raw else []
        return cls(
            observation_id=str(data.get("observation_id", "")),
            frames=frames,
            stats=dict(data.get("stats", {})),
            masks=masks,
            boxes_xyxy=list(data.get("boxes_xyxy", [])),
            scores=[float(s) for s in data.get("scores", [])],
            labels=[str(label) for label in data.get("labels", [])],
            embeddings=embeddings,
            camera_ids=[str(c) for c in data.get("camera_ids", [])],
            latency_ms=float(data.get("latency_ms", 0.0)),
            extra=dict(data.get("extra", {})),
        )


@dataclass
class SegmentResult:
    """Result returned by ``segmenter.segment``."""

    found: bool
    masks: np.ndarray | None = None
    boxes_xyxy: list[list[float]] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    mask: np.ndarray | None = None
    score: float | None = None
    box_xyxy: list[float] | None = None
    mask_shape: list[int] | None = None
    reason: str = ""
    latency_ms: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.boxes_xyxy = [
            box
            for box in (_normalize_box(b) for b in self.boxes_xyxy)
            if box is not None
        ]
        self.box_xyxy = _normalize_box(self.box_xyxy)
        if (
            self.mask is None
            and self.masks is not None
            and self.masks.ndim >= 3
            and len(self.masks) > 0
        ):
            self.mask = self.masks[0]
        if self.mask_shape is None and self.mask is not None:
            self.mask_shape = [int(d) for d in self.mask.shape[:2]]
        if self.score is None and self.scores:
            self.score = float(self.scores[0])
        if self.box_xyxy is None and self.boxes_xyxy:
            self.box_xyxy = list(self.boxes_xyxy[0])

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a wire-compatible dictionary."""
        return {
            "found": bool(self.found),
            "masks": self.masks,
            "boxes_xyxy": [list(b) for b in self.boxes_xyxy],
            "scores": [float(s) for s in self.scores],
            "labels": [str(label) for label in self.labels],
            "mask": self.mask,
            "score": float(self.score) if self.score is not None else None,
            "box_xyxy": list(self.box_xyxy) if self.box_xyxy is not None else None,
            "mask_shape": list(self.mask_shape)
            if self.mask_shape is not None
            else None,
            "reason": self.reason,
            "latency_ms": float(self.latency_ms),
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SegmentResult:
        """Deserialize from a dictionary."""
        masks = data.get("masks")
        if masks is not None and not isinstance(masks, np.ndarray):
            masks = np.asarray(masks)
        mask = data.get("mask")
        if mask is not None and not isinstance(mask, np.ndarray):
            mask = np.asarray(mask)
        score_raw = data.get("score")
        mask_shape_raw = data.get("mask_shape")
        return cls(
            found=bool(data.get("found", False)),
            masks=masks,
            boxes_xyxy=list(data.get("boxes_xyxy", [])),
            scores=[float(s) for s in data.get("scores", [])],
            labels=[str(label) for label in data.get("labels", [])],
            mask=mask,
            score=float(score_raw) if score_raw is not None else None,
            box_xyxy=data.get("box_xyxy"),
            mask_shape=(
                [int(d) for d in mask_shape_raw] if mask_shape_raw is not None else None
            ),
            reason=str(data.get("reason", "") or ""),
            latency_ms=float(data.get("latency_ms", 0.0)),
            extra=dict(data.get("extra", {})),
        )


@dataclass
class AMModelMeta:
    """Metadata returned by ``am_actor.describe``."""

    role: str = "am_actor"
    action_dim: int = 0
    action_horizon: int = 1
    proprio_dim: int = 0
    image_keys: list[str] = field(default_factory=list)
    control_hz: float = 0.0
    capabilities: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a wire-compatible dictionary."""
        return {
            "role": self.role,
            "action_dim": int(self.action_dim),
            "action_horizon": int(self.action_horizon),
            "proprio_dim": int(self.proprio_dim),
            "image_keys": [str(k) for k in self.image_keys],
            "control_hz": float(self.control_hz),
            "capabilities": [str(c) for c in self.capabilities],
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AMModelMeta:
        """Deserialize from a dictionary."""
        return cls(
            role=str(data.get("role", "am_actor")),
            action_dim=int(data.get("action_dim", 0)),
            action_horizon=int(data.get("action_horizon", 1)),
            proprio_dim=int(data.get("proprio_dim", 0)),
            image_keys=[str(k) for k in data.get("image_keys", [])],
            control_hz=float(data.get("control_hz", 0.0)),
            capabilities=[str(c) for c in data.get("capabilities", [])],
            extra=dict(data.get("extra", {})),
        )


@dataclass
class ActionPrediction:
    """Result returned by ``am_actor.act``."""

    actions: np.ndarray
    horizon: int = 1
    done_prob: float = 0.0
    session_id: str | None = None
    latency_ms: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.actions, np.ndarray):
            self.actions = np.asarray(self.actions, dtype=np.float32)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a wire-compatible dictionary."""
        return {
            "actions": self.actions,
            "horizon": int(self.horizon),
            "done_prob": float(self.done_prob),
            "session_id": self.session_id,
            "latency_ms": float(self.latency_ms),
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ActionPrediction:
        """Deserialize from a dictionary."""
        actions = data.get("actions", [])
        if not isinstance(actions, np.ndarray):
            actions = np.asarray(actions, dtype=np.float32)
        session_id = data.get("session_id")
        return cls(
            actions=actions,
            horizon=int(data.get("horizon", 1)),
            done_prob=float(data.get("done_prob", 0.0)),
            session_id=str(session_id) if session_id is not None else None,
            latency_ms=float(data.get("latency_ms", 0.0)),
            extra=dict(data.get("extra", {})),
        )


@dataclass
class CustomResult:
    """Result returned by ``custom.invoke``."""

    ok: bool = True
    payload: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a wire-compatible dictionary."""
        return {
            "ok": bool(self.ok),
            "payload": dict(self.payload),
            "latency_ms": float(self.latency_ms),
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CustomResult:
        """Deserialize from a dictionary."""
        return cls(
            ok=bool(data.get("ok", True)),
            payload=dict(data.get("payload", {})),
            latency_ms=float(data.get("latency_ms", 0.0)),
            extra=dict(data.get("extra", {})),
        )
