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

"""Consolidated image decoding, encoding, hashing, and resizing helpers."""

from __future__ import annotations

import base64
import hashlib
import io
import os
import struct
import urllib.parse
import zlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def detect_media_type(data: bytes) -> str:
    """Detect image MIME subtype from raw encoded bytes."""
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(_PNG_SIGNATURE):
        return "image/png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "application/octet-stream"


def png_dimensions(data: bytes) -> tuple[int, int]:
    """Return ``(width, height)`` from a PNG header, or ``(0, 0)`` if not a PNG."""
    if data.startswith(_PNG_SIGNATURE) and len(data) >= 24:
        w, h = struct.unpack(">II", data[16:24])
        return int(w), int(h)
    return (0, 0)


def normalize_rgb_array(arr: np.ndarray, *, strict: bool = False) -> np.ndarray:
    """Normalize a numpy image array to a contiguous ``HxWx3`` ``uint8`` RGB ndarray."""
    out = np.asarray(arr)
    if strict:
        if out.ndim != 3 or out.shape[2] != 3:
            raise ValueError(f"expected HxWx3 uint8 RGB ndarray, got {out.shape}")
        if out.dtype != np.uint8 or not out.flags["C_CONTIGUOUS"]:
            return np.ascontiguousarray(out, dtype=np.uint8)
        return out

    if out.ndim == 2:
        out = np.repeat(out[:, :, None], 3, axis=2)
    elif out.ndim == 3 and out.shape[2] == 4:
        out = out[:, :, :3]
    if out.ndim != 3 or out.shape[2] < 3:
        raise ValueError(f"expected HxWx3 numpy image, got shape {out.shape}")
    if out.shape[2] > 3:
        out = out[:, :, :3]
    if out.dtype != np.uint8:
        out = np.clip(out, 0, 255).astype(np.uint8)
    if not out.flags["C_CONTIGUOUS"]:
        out = np.ascontiguousarray(out, dtype=np.uint8)
    return out


def image_sha256(image: np.ndarray | bytes) -> str:
    """Return deterministic SHA-256 hex digest for an RGB array or raw encoded bytes."""
    if isinstance(image, np.ndarray):
        arr = normalize_rgb_array(image)
        header = f"{arr.shape[0]}x{arr.shape[1]}:".encode("ascii")
        return hashlib.sha256(header + arr.tobytes()).hexdigest()
    return hashlib.sha256(bytes(image)).hexdigest()


def encode_png_stdlib(rgb: np.ndarray) -> bytes:
    """Encode an ``HxWx3`` ``uint8`` array to PNG without requiring Pillow."""
    arr = normalize_rgb_array(rgb)
    height, width = arr.shape[:2]
    rows = b"".join(b"\x00" + arr[y].tobytes() for y in range(height))
    compressed = zlib.compress(rows, level=1)

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        _PNG_SIGNATURE
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", compressed)
        + _chunk(b"IEND", b"")
    )


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def decode_png_stdlib(raw: bytes) -> np.ndarray:
    """Decode an uncompressed/filtered 8-bit non-interlaced PNG without Pillow."""
    if not raw.startswith(_PNG_SIGNATURE):
        raise ValueError("not a PNG payload")
    pos = len(_PNG_SIGNATURE)
    width = 0
    height = 0
    bit_depth = 0
    color_type = -1
    idat_parts: list[bytes] = []

    while pos + 8 <= len(raw):
        length, ctype = struct.unpack(">I4s", raw[pos : pos + 8])
        pos += 8
        if pos + length + 4 > len(raw):
            raise ValueError("truncated PNG chunk")
        chunk_data = raw[pos : pos + length]
        pos += length + 4  # skip data + CRC
        if ctype == b"IHDR":
            if len(chunk_data) != 13:
                raise ValueError("invalid PNG IHDR length")
            (
                width,
                height,
                bit_depth,
                color_type,
                compression,
                filter_method,
                interlace,
            ) = struct.unpack(">IIBBBBB", chunk_data)
            if (
                bit_depth != 8
                or compression != 0
                or filter_method != 0
                or interlace != 0
                or color_type not in {0, 2, 6}
            ):
                raise ValueError(
                    "Pillow is required for non-8bit, indexed, or interlaced PNGs"
                )
        elif ctype == b"IDAT":
            idat_parts.append(chunk_data)
        elif ctype == b"IEND":
            break

    if width <= 0 or height <= 0 or not idat_parts:
        raise ValueError("invalid PNG stream")

    bpp = {0: 1, 2: 3, 6: 4}[color_type]
    stride = width * bpp
    decompressed = zlib.decompress(b"".join(idat_parts))
    expected_len = height * (1 + stride)
    if len(decompressed) != expected_len:
        raise ValueError(
            f"PNG scanline size mismatch: expected {expected_len}, got {len(decompressed)}"
        )

    out = bytearray(height * stride)
    prev_row = bytes(stride)
    for y in range(height):
        src_off = y * (1 + stride)
        ftype = decompressed[src_off]
        scan = decompressed[src_off + 1 : src_off + 1 + stride]
        recon = bytearray(stride)
        if ftype == 0:
            recon[:] = scan
        elif ftype == 1:
            for i in range(stride):
                left = recon[i - bpp] if i >= bpp else 0
                recon[i] = (scan[i] + left) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                recon[i] = (scan[i] + prev_row[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                left = recon[i - bpp] if i >= bpp else 0
                up = prev_row[i]
                recon[i] = (scan[i] + ((left + up) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                left = recon[i - bpp] if i >= bpp else 0
                up = prev_row[i]
                up_left = prev_row[i - bpp] if i >= bpp else 0
                recon[i] = (scan[i] + _paeth_predictor(left, up, up_left)) & 0xFF
        else:
            raise ValueError(f"unsupported PNG filter type {ftype}")
        out[y * stride : (y + 1) * stride] = recon
        prev_row = bytes(recon)

    arr = np.frombuffer(bytes(out), dtype=np.uint8).reshape((height, width, bpp))
    return normalize_rgb_array(arr)


def resize_rgb_array(rgb: np.ndarray, max_side: int | None) -> np.ndarray:
    """Resize ``rgb`` preserving aspect ratio so ``max(H, W) <= max_side``."""
    if max_side is None or max_side <= 0:
        return rgb
    h, w = rgb.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return rgb
    scale = float(max_side) / float(longest)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    try:
        from PIL import Image

        pil = Image.fromarray(normalize_rgb_array(rgb))
        resized = pil.resize((new_w, new_h), Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.uint8)
    except ImportError:
        row_idx = np.linspace(0, h - 1, new_h, dtype=np.intp)
        col_idx = np.linspace(0, w - 1, new_w, dtype=np.intp)
        return np.ascontiguousarray(rgb[row_idx][:, col_idx], dtype=np.uint8)


def decode_bytes_to_rgb(raw: bytes) -> np.ndarray:
    """Decode encoded image bytes (PNG/JPEG/WEBP) into an ``HxWx3`` ``uint8`` RGB array."""
    if not raw:
        raise ValueError("image payload is empty")
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as img:
            return np.ascontiguousarray(np.asarray(img.convert("RGB"), dtype=np.uint8))
    except ImportError as exc:
        if raw.startswith(_PNG_SIGNATURE):
            return decode_png_stdlib(raw)
        raise ValueError(
            "Pillow is required to decode compressed image bytes into RGB arrays"
        ) from exc


def encode_rgb_bytes(
    rgb: np.ndarray, *, image_format: str = "jpeg", jpeg_quality: int = 80
) -> tuple[str, bytes]:
    """Encode an ``HxWx3`` ``uint8`` array to ``(mime_type, encoded_bytes)``."""
    fmt = image_format.lower().strip()
    if fmt == "jpg":
        fmt = "jpeg"
    if fmt not in {"jpeg", "png", "webp"}:
        fmt = "jpeg"
    arr = normalize_rgb_array(rgb)
    try:
        from PIL import Image

        pil = Image.fromarray(arr)
        buf = io.BytesIO()
        if fmt == "jpeg":
            pil.convert("RGB").save(buf, format="JPEG", quality=int(jpeg_quality))
            return "image/jpeg", buf.getvalue()
        if fmt == "webp":
            pil.convert("RGB").save(buf, format="WEBP", quality=int(jpeg_quality))
            return "image/webp", buf.getvalue()
        pil.save(buf, format="PNG")
        return "image/png", buf.getvalue()
    except ImportError:
        return "image/png", encode_png_stdlib(arr)


def file_url_to_path(url: str) -> Path:
    """Convert a ``file://`` URI to a local ``Path``."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "file":
        raise ValueError(f"expected file:// URI, got {url!r}")
    if parsed.netloc not in {"", "localhost"}:
        raise ValueError(f"unsupported file:// host {parsed.netloc!r}")
    raw_path = urllib.parse.unquote(parsed.path)
    if (
        os.name == "nt"
        and raw_path.startswith("/")
        and len(raw_path) > 2
        and raw_path[2] == ":"
    ):
        raw_path = raw_path[1:]
    return Path(raw_path)


def decode_image_bytes(image: Any) -> tuple[bytes, str]:
    """Extract ``(raw_bytes, media_type)`` from bytes, data URL, or base64 string."""
    if isinstance(image, (bytes, bytearray, memoryview)):
        raw = bytes(image)
        if not raw:
            raise ValueError("image payload is empty")
        return raw, detect_media_type(raw)

    if isinstance(image, str):
        text = image.strip()
        if not text:
            raise ValueError("image payload is empty")
        if text.startswith("data:") and ";base64," in text:
            header, b64_part = text.split(";base64,", 1)
            media_type = header[5:] or "application/octet-stream"
            raw = base64.b64decode(b64_part, validate=True)
            if not raw:
                raise ValueError("image payload is empty")
            if media_type == "application/octet-stream":
                media_type = detect_media_type(raw)
            return raw, media_type
        raw = base64.b64decode(text, validate=True)
        if not raw:
            raise ValueError("image payload is empty")
        return raw, detect_media_type(raw)

    raise ValueError(f"unsupported image input type: {type(image).__name__}")


def decode_image_rgb(image: Any, *, strict_ndarray: bool = False) -> np.ndarray:
    """Decode ``np.ndarray``, image bytes, data URL, base64, or mapping into ``HxWx3`` ``uint8`` RGB."""
    if isinstance(image, np.ndarray):
        return normalize_rgb_array(image, strict=strict_ndarray)
    if isinstance(image, Mapping):
        if "rgb" in image and isinstance(image["rgb"], np.ndarray):
            return normalize_rgb_array(image["rgb"], strict=strict_ndarray)
        if "bytes" in image and isinstance(
            image["bytes"], (bytes, bytearray, memoryview)
        ):
            return decode_bytes_to_rgb(bytes(image["bytes"]))
        if "data_url" in image and isinstance(image["data_url"], str):
            raw, _ = decode_image_bytes(image["data_url"])
            return decode_bytes_to_rgb(raw)
        raise ValueError(
            "mapping image payload must contain 'rgb', 'bytes', or 'data_url'"
        )
    raw, _ = decode_image_bytes(image)
    return decode_bytes_to_rgb(raw)


def decode_image_pil(image: Any) -> tuple[Any, int, int, str]:
    """Decode ``np.ndarray``, raw image ``bytes``, or base64/data-URL ``str`` into a PIL RGB image.

    Returns:
        Tuple of ``(pil_image, width, height, sha256_digest)``.
    """
    from PIL import Image

    if isinstance(image, np.ndarray):
        arr = normalize_rgb_array(image, strict=True)
        digest = image_sha256(arr)
        pil_img = Image.fromarray(arr, mode="RGB")
        return pil_img, int(arr.shape[1]), int(arr.shape[0]), digest

    raw, _ = decode_image_bytes(image)
    digest = image_sha256(raw)
    with Image.open(io.BytesIO(raw)) as src:
        pil_img = src.convert("RGB")
    w, h = pil_img.size
    return pil_img, int(w), int(h), digest
