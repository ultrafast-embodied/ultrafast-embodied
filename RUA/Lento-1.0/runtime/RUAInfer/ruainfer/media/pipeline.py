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

"""Ingress media pipeline offloading decode/resize/encode from RUA agents."""

from __future__ import annotations

import base64
import hashlib
import io
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .image_io import (
    decode_bytes_to_rgb,
    decode_image_bytes,
    detect_media_type,
    encode_rgb_bytes,
    normalize_rgb_array,
    png_dimensions,
    resize_rgb_array,
)


@dataclass
class MediaFrame:
    """Normalized frame stored by the RUAInfer ingress media pipeline."""

    frame_id: str
    content_sha256: str
    rgb: np.ndarray | None
    encoded_bytes: bytes | None
    media_type: str
    width: int
    height: int
    camera: str = "primary"
    timestamp_s: float = field(default_factory=time.time)
    meta: dict[str, Any] = field(default_factory=dict)


class IngressMediaPipeline:
    """Decodes, hashes, resizes, and encodes multimodal frames on the infra tier."""

    def __init__(self, *, max_encode_cache_entries: int = 512) -> None:
        self._max_encode_cache_entries = max(16, int(max_encode_cache_entries))
        self._lock = threading.Lock()
        self._encode_cache: OrderedDict[tuple[str, int | None, str, int], str] = (
            OrderedDict()
        )
        self._ingest_count = 0
        self._cache_hits = 0

    def ingest(
        self,
        payload: Any,
        *,
        camera: str = "primary",
        max_side: int | None = None,
        target_format: str | None = None,
        jpeg_quality: int = 80,
        timestamp_s: float | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> MediaFrame:
        """Ingest numpy RGB, raw image bytes, data URL, or mapping into a ``MediaFrame``."""
        ts = float(timestamp_s) if timestamp_s is not None else time.time()
        extra_meta = dict(meta or {})

        rgb: np.ndarray | None = None
        encoded_bytes: bytes | None = None
        media_type = "application/octet-stream"
        width = 0
        height = 0

        if isinstance(payload, np.ndarray):
            arr = normalize_rgb_array(payload)
            if max_side is not None:
                arr = normalize_rgb_array(resize_rgb_array(arr, max_side))
            rgb = arr
            height, width = rgb.shape[:2]
            media_type = "image/x-raw-rgb"
            sha_input = rgb.tobytes()
            if target_format is not None:
                media_type, encoded_bytes = encode_rgb_bytes(
                    rgb, image_format=target_format, jpeg_quality=jpeg_quality
                )
        else:
            raw_bytes: bytes
            if isinstance(payload, Mapping):
                if "rgb" in payload and isinstance(payload["rgb"], np.ndarray):
                    return self.ingest(
                        payload["rgb"],
                        camera=str(payload.get("camera", camera)),
                        max_side=max_side,
                        target_format=target_format,
                        jpeg_quality=jpeg_quality,
                        timestamp_s=payload.get("timestamp_s", ts),
                        meta=payload.get("meta") or extra_meta,
                    )
                if "bytes" in payload and isinstance(
                    payload["bytes"], (bytes, bytearray, memoryview)
                ):
                    raw_bytes = bytes(payload["bytes"])
                    media_type = str(
                        payload.get("media_type") or detect_media_type(raw_bytes)
                    )
                elif "data_url" in payload and isinstance(payload["data_url"], str):
                    return self.ingest(
                        payload["data_url"],
                        camera=str(payload.get("camera", camera)),
                        max_side=max_side,
                        target_format=target_format,
                        jpeg_quality=jpeg_quality,
                        timestamp_s=payload.get("timestamp_s", ts),
                        meta=payload.get("meta") or extra_meta,
                    )
                else:
                    raise ValueError(
                        "mapping media payload must contain 'rgb', 'bytes', or 'data_url'"
                    )
            elif isinstance(payload, (bytes, bytearray, memoryview)):
                raw_bytes = bytes(payload)
                media_type = detect_media_type(raw_bytes)
            elif isinstance(payload, str):
                text = payload.strip()
                if not (text.startswith("data:") and ";base64," in text):
                    raise ValueError(
                        "string media payload must be a base64 'data:image/...' URL"
                    )
                raw_bytes, media_type = decode_image_bytes(text)
            else:
                raise TypeError(
                    f"unsupported media payload type {type(payload).__name__}"
                )

            encoded_bytes = raw_bytes
            if media_type == "application/octet-stream":
                media_type = detect_media_type(raw_bytes)
            width, height = png_dimensions(raw_bytes)
            if max_side is not None or target_format is not None:
                try:
                    decoded = decode_bytes_to_rgb(raw_bytes)
                    rgb = resize_rgb_array(decoded, max_side)
                    height, width = rgb.shape[:2]
                    if target_format is not None:
                        media_type, encoded_bytes = encode_rgb_bytes(
                            rgb, image_format=target_format, jpeg_quality=jpeg_quality
                        )
                except ValueError:
                    pass
            elif width == 0 or height == 0:
                try:
                    from PIL import Image

                    with Image.open(io.BytesIO(raw_bytes)) as img:
                        width, height = img.size
                except Exception:
                    pass
            sha_input = rgb.tobytes() if rgb is not None else encoded_bytes or b""

        digest = hashlib.sha256(sha_input).hexdigest()
        with self._lock:
            self._ingest_count += 1
        return MediaFrame(
            frame_id=uuid.uuid4().hex[:16],
            content_sha256=digest,
            rgb=rgb,
            encoded_bytes=encoded_bytes,
            media_type=media_type,
            width=int(width),
            height=int(height),
            camera=str(camera or "primary"),
            timestamp_s=ts,
            meta=extra_meta,
        )

    def to_rgb_array(self, frame: MediaFrame) -> np.ndarray:
        """Return contiguous uint8 HxWx3 RGB ndarray for ``frame``."""
        if frame.rgb is not None:
            return frame.rgb
        if frame.encoded_bytes is not None:
            rgb = decode_bytes_to_rgb(frame.encoded_bytes)
            frame.rgb = rgb
            frame.height, frame.width = rgb.shape[:2]
            return rgb
        raise ValueError(f"MediaFrame {frame.frame_id!r} has neither rgb nor bytes")

    def to_data_url(
        self,
        frame: MediaFrame,
        *,
        max_side: int | None = None,
        image_format: str = "jpeg",
        jpeg_quality: int = 80,
    ) -> str:
        """Encode ``frame`` as a cached base64 ``data:image/...`` URL."""
        req_fmt = image_format.lower().strip()
        if req_fmt == "jpg":
            req_fmt = "jpeg"
        key = (frame.content_sha256, max_side, req_fmt, int(jpeg_quality))
        with self._lock:
            cached = self._encode_cache.get(key)
            if cached is not None:
                self._encode_cache.move_to_end(key)
                self._cache_hits += 1
                return cached

        if (
            frame.encoded_bytes is not None
            and frame.media_type == f"image/{req_fmt}"
            and (
                max_side is None
                or (frame.width and max(frame.width, frame.height) <= max_side)
            )
        ):
            mime = frame.media_type
            raw = frame.encoded_bytes
        else:
            try:
                rgb = self.to_rgb_array(frame)
                if max_side is not None:
                    rgb = resize_rgb_array(rgb, max_side)
                mime, raw = encode_rgb_bytes(
                    rgb, image_format=req_fmt, jpeg_quality=jpeg_quality
                )
            except ValueError:
                if frame.encoded_bytes is None:
                    raise
                mime = frame.media_type
                raw = frame.encoded_bytes

        data_url = f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"
        with self._lock:
            self._encode_cache[key] = data_url
            self._encode_cache.move_to_end(key)
            while len(self._encode_cache) > self._max_encode_cache_entries:
                self._encode_cache.popitem(last=False)
        return data_url

    def stats(self) -> dict[str, Any]:
        """Return media pipeline counters."""
        with self._lock:
            return {
                "ingested_frames": self._ingest_count,
                "encode_cache_entries": len(self._encode_cache),
                "encode_cache_hits": self._cache_hits,
            }
