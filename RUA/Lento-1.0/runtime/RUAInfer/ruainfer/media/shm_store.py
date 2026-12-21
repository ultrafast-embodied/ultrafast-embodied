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

"""Single-host ``/dev/shm`` zero-copy media store for multimodal frames."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.parse
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .image_io import (
    decode_bytes_to_rgb,
    decode_image_rgb,
    encode_png_stdlib,
    file_url_to_path,
    image_sha256,
    normalize_rgb_array,
    resize_rgb_array,
)

DEFAULT_SHM_MEDIA_ROOT = Path("/dev/shm/ruainfer/media")
SHM_MEDIA_ROOT_ENV = "RUAINFER_SHM_MEDIA_ROOT"
SHM_URI_SCHEME = "shm://"
FRAME_REF_SCHEME = "ruainfer://frame/"
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_ALLOWED_SHM_PREFIX = Path("/dev/shm")


def validate_frame_id(frame_id: str) -> str:
    """Validate and return a safe shared-memory frame identifier."""
    cleaned = str(frame_id).strip()
    if (
        not cleaned
        or cleaned in {".", ".."}
        or ".." in cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or not _SAFE_ID_RE.fullmatch(cleaned)
    ):
        raise ValueError(f"unsafe shared-memory frame_id: {frame_id!r}")
    return cleaned


def parse_frame_uri_options(
    value: Any,
) -> tuple[str | None, dict[str, Any]]:
    """Extract ``(frame_ref, render_options)`` if ``value`` encodes a frame ref."""
    if isinstance(value, str):
        raw = value.strip()
        if raw.startswith(FRAME_REF_SCHEME):
            rest = raw[len(FRAME_REF_SCHEME) :]
            if "?" in rest:
                ref_part, query_part = rest.split("?", 1)
                params = urllib.parse.parse_qs(query_part)
                opts: dict[str, Any] = {}
                if "max_side" in params and params["max_side"][0]:
                    opts["max_side"] = int(params["max_side"][0])
                fmt_val = params.get("format") or params.get("image_format")
                if fmt_val and fmt_val[0]:
                    opts["image_format"] = str(fmt_val[0])
                q_val = params.get("quality") or params.get("jpeg_quality")
                if q_val and q_val[0]:
                    opts["jpeg_quality"] = int(q_val[0])
                return ref_part.strip("/") or None, opts
            return rest.strip("/") or None, {}
        return None, {}
    if isinstance(value, Mapping):
        ref = value.get("frame_ref") or value.get("__ruainfer_frame_ref__")
        if isinstance(ref, str) and ref.strip():
            cleaned = ref.strip()
            if cleaned.startswith(FRAME_REF_SCHEME):
                return parse_frame_uri_options(cleaned)
            opts = {}
            for key in ("max_side", "image_format", "jpeg_quality"):
                if value.get(key) is not None:
                    opts[key] = value[key]
            return cleaned, opts
    return None, {}


def parse_frame_ref(value: Any) -> str | None:
    """Return bare ``frame_ref`` identifier if ``value`` references a stored frame."""
    ref, _ = parse_frame_uri_options(value)
    return ref


def is_shm_media_uri(value: Any) -> bool:
    """Return True if ``value`` looks like a ``shm://``, ``ruainfer://frame/``, or ``file://`` media reference."""
    if isinstance(value, ShmFrameRef):
        return True
    if isinstance(value, Mapping):
        return any(
            isinstance(value.get(k), str) and bool(value.get(k))
            for k in (
                "frame_ref",
                "__ruainfer_frame_ref__",
                "shm_uri",
                "file_url",
                "npy_path",
            )
        )
    if isinstance(value, str):
        text = value.strip()
        return text.startswith((SHM_URI_SCHEME, FRAME_REF_SCHEME, "file://"))
    return False


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, target)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_npy(target: Path, arr: np.ndarray) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp, "wb") as fh:
            np.save(fh, arr, allow_pickle=False)
        os.replace(tmp, target)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


@dataclass(frozen=True)
class ShmFrameRef:
    """Metadata handle for a frame stored in ``ShmMediaStore``."""

    frame_id: str
    content_sha256: str
    width: int
    height: int
    dtype: str
    shape: tuple[int, int, int]
    npy_path: Path
    png_path: Path
    meta_path: Path
    shm_uri: str
    file_url: str
    npy_file_url: str
    created_at: float
    camera: str = "primary"

    def to_dict(self) -> dict[str, Any]:
        """Serialize handle metadata to a JSON-compatible dictionary."""
        return {
            "frame_id": self.frame_id,
            "frame_ref": self.frame_id,
            "content_sha256": self.content_sha256,
            "width": self.width,
            "height": self.height,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "npy_path": str(self.npy_path),
            "png_path": str(self.png_path),
            "meta_path": str(self.meta_path),
            "shm_uri": self.shm_uri,
            "file_url": self.file_url,
            "npy_file_url": self.npy_file_url,
            "created_at": self.created_at,
            "camera": self.camera,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ShmFrameRef:
        """Reconstruct a ``ShmFrameRef`` from serialized metadata."""
        shape_raw = data["shape"]
        shape = (int(shape_raw[0]), int(shape_raw[1]), int(shape_raw[2]))
        npy_path = Path(str(data["npy_path"]))
        png_path = Path(str(data["png_path"]))
        meta_path = Path(str(data["meta_path"]))
        fid = str(data["frame_id"])
        return cls(
            frame_id=fid,
            content_sha256=str(data["content_sha256"]),
            width=int(data["width"]),
            height=int(data["height"]),
            dtype=str(data.get("dtype", "uint8")),
            shape=shape,
            npy_path=npy_path,
            png_path=png_path,
            meta_path=meta_path,
            shm_uri=str(data.get("shm_uri", f"{SHM_URI_SCHEME}{fid}")),
            file_url=str(data.get("file_url") or png_path.resolve().as_uri()),
            npy_file_url=str(data.get("npy_file_url") or npy_path.resolve().as_uri()),
            created_at=float(data.get("created_at", 0.0)),
            camera=str(data.get("camera", "primary")),
        )


class ShmMediaStore:
    """Content-addressed single-host ``/dev/shm`` store backed by ``.npy`` mmap and ``.png``."""

    def __init__(self, root: str | Path | None = None) -> None:
        if root is None:
            env_root = os.environ.get(SHM_MEDIA_ROOT_ENV)
            base = Path(env_root) if env_root else DEFAULT_SHM_MEDIA_ROOT
        else:
            base = Path(root)
        self._root = base.resolve()
        self._lock = threading.Lock()

    @property
    def root(self) -> Path:
        """Return the resolved directory root for this shared-memory store."""
        return self._root

    def _paths_for_id(self, frame_id: str) -> tuple[Path, Path, Path]:
        fid = validate_frame_id(frame_id)
        return (
            self._root / f"{fid}.npy",
            self._root / f"{fid}.png",
            self._root / f"{fid}.json",
        )

    def _is_allowed_local_path(self, path: Path) -> bool:
        resolved = path.resolve()
        if resolved.is_relative_to(self._root):
            return True
        if _ALLOWED_SHM_PREFIX.exists() and resolved.is_relative_to(
            _ALLOWED_SHM_PREFIX.resolve()
        ):
            return True
        return False

    def put_rgb(
        self,
        rgb: np.ndarray,
        *,
        camera: str = "primary",
        frame_id: str | None = None,
        write_png: bool = True,
        max_side: int | None = None,
    ) -> ShmFrameRef:
        """Write an RGB ndarray into ``/dev/shm`` as ``.npy`` (mmap) and optional ``.png``."""
        arr = normalize_rgb_array(rgb)
        if max_side is not None:
            arr = normalize_rgb_array(resize_rgb_array(arr, max_side))
        digest = image_sha256(arr)
        fid = validate_frame_id(frame_id) if frame_id is not None else digest[:32]
        npy_path, png_path, meta_path = self._paths_for_id(fid)
        height, width = int(arr.shape[0]), int(arr.shape[1])
        shape = (height, width, 3)
        now = time.time()

        with self._lock:
            self._root.mkdir(parents=True, exist_ok=True)
            if not npy_path.is_file():
                _atomic_write_npy(npy_path, arr)
            if write_png and not png_path.is_file():
                _atomic_write_bytes(png_path, encode_png_stdlib(arr))
            ref = ShmFrameRef(
                frame_id=fid,
                content_sha256=digest,
                width=width,
                height=height,
                dtype="uint8",
                shape=shape,
                npy_path=npy_path,
                png_path=png_path,
                meta_path=meta_path,
                shm_uri=f"{SHM_URI_SCHEME}{fid}",
                file_url=png_path.resolve().as_uri(),
                npy_file_url=npy_path.resolve().as_uri(),
                created_at=now,
                camera=str(camera or "primary"),
            )
            if not meta_path.is_file():
                _atomic_write_bytes(
                    meta_path,
                    (json.dumps(ref.to_dict(), sort_keys=True) + "\n").encode("utf-8"),
                )
            else:
                try:
                    os.utime(meta_path, None)
                except OSError:
                    pass
            return ref

    def put(
        self,
        payload: Any,
        *,
        camera: str = "primary",
        frame_id: str | None = None,
        write_png: bool = True,
        max_side: int | None = None,
    ) -> ShmFrameRef:
        """Decode ``payload`` (ndarray, bytes, data URL, base64, mapping) and store in ``/dev/shm``."""
        arr = decode_image_rgb(payload)
        return self.put_rgb(
            arr,
            camera=camera,
            frame_id=frame_id,
            write_png=write_png,
            max_side=max_side,
        )

    def _parse_ref(
        self, ref_or_uri: str | Mapping[str, Any] | ShmFrameRef
    ) -> tuple[str | None, Path | None, dict[str, Any]]:
        if isinstance(ref_or_uri, ShmFrameRef):
            return validate_frame_id(ref_or_uri.frame_id), None, {}

        if isinstance(ref_or_uri, Mapping):
            for key in (
                "shm_uri",
                "file_url",
                "frame_ref",
                "__ruainfer_frame_ref__",
                "frame_id",
            ):
                val = ref_or_uri.get(key)
                if isinstance(val, str) and val.strip():
                    fid, path, opts = self._parse_ref(val.strip())
                    for opt_k in ("max_side", "image_format", "jpeg_quality"):
                        if ref_or_uri.get(opt_k) is not None and opt_k not in opts:
                            opts[opt_k] = ref_or_uri[opt_k]
                    return fid, path, opts
            npy_raw = ref_or_uri.get("npy_path")
            if isinstance(npy_raw, str) and npy_raw.strip():
                p = Path(npy_raw.strip())
                if not self._is_allowed_local_path(p):
                    raise ValueError(f"path outside allowed /dev/shm root: {p}")
                return None, p.resolve(), {}
            raise ValueError("mapping does not contain a valid frame reference")

        if not isinstance(ref_or_uri, str):
            raise TypeError(
                f"unsupported frame reference type: {type(ref_or_uri).__name__}"
            )

        raw = ref_or_uri.strip()
        if not raw:
            raise ValueError("frame reference must be non-empty")

        opts: dict[str, Any] = {}
        if "?" in raw and raw.startswith((SHM_URI_SCHEME, FRAME_REF_SCHEME)):
            base_part, query_part = raw.split("?", 1)
            params = urllib.parse.parse_qs(query_part)
            if "max_side" in params and params["max_side"][0]:
                opts["max_side"] = int(params["max_side"][0])
            fmt_val = params.get("format") or params.get("image_format")
            if fmt_val and fmt_val[0]:
                opts["image_format"] = str(fmt_val[0])
            q_val = params.get("quality") or params.get("jpeg_quality")
            if q_val and q_val[0]:
                opts["jpeg_quality"] = int(q_val[0])
            raw = base_part

        if raw.startswith(FRAME_REF_SCHEME):
            fid = raw[len(FRAME_REF_SCHEME) :].strip("/")
            return validate_frame_id(fid), None, opts

        if raw.startswith(SHM_URI_SCHEME):
            rest = raw[len(SHM_URI_SCHEME) :].strip("/")
            if rest.startswith("ruainfer/media/"):
                rest = rest[len("ruainfer/media/") :]
            for suffix in (".npy", ".png", ".json"):
                if rest.endswith(suffix):
                    rest = rest[: -len(suffix)]
                    break
            return validate_frame_id(rest), None, opts

        if raw.startswith("file://"):
            path = file_url_to_path(raw).resolve()
            if not self._is_allowed_local_path(path):
                raise ValueError(f"file:// URL outside allowed /dev/shm root: {raw!r}")
            if path.is_relative_to(self._root) and path.suffix in {
                ".npy",
                ".png",
                ".json",
            }:
                return validate_frame_id(path.stem), path, opts
            return None, path, opts

        return validate_frame_id(raw), None, opts

    def resolve_ref(
        self, ref_or_uri: str | Mapping[str, Any] | ShmFrameRef
    ) -> ShmFrameRef:
        """Resolve metadata ``ShmFrameRef`` for an existing shared-memory frame."""
        fid, path, _ = self._parse_ref(ref_or_uri)
        if fid is None:
            if path is None:
                raise KeyError(f"cannot resolve frame reference {ref_or_uri!r}")
            if (
                path.suffix in {".npy", ".png", ".json"}
                and path.with_suffix(".json").is_file()
            ):
                fid = validate_frame_id(path.stem)
                meta_path = path.with_suffix(".json")
            else:
                raise KeyError(f"no ShmMediaStore metadata for path {path}")
        else:
            _, _, meta_path = self._paths_for_id(fid)

        if meta_path.is_file():
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            return ShmFrameRef.from_dict(data)

        npy_path, png_path, meta_path = self._paths_for_id(fid)
        if not npy_path.is_file():
            raise KeyError(f"unknown shared-memory frame_ref {fid!r}")
        arr = np.load(str(npy_path), mmap_mode="r", allow_pickle=False)
        h, w = int(arr.shape[0]), int(arr.shape[1])
        return ShmFrameRef(
            frame_id=fid,
            content_sha256=fid,
            width=w,
            height=h,
            dtype=str(arr.dtype),
            shape=(h, w, int(arr.shape[2])),
            npy_path=npy_path,
            png_path=png_path,
            meta_path=meta_path,
            shm_uri=f"{SHM_URI_SCHEME}{fid}",
            file_url=png_path.resolve().as_uri(),
            npy_file_url=npy_path.resolve().as_uri(),
            created_at=npy_path.stat().st_mtime,
        )

    def resolve_mmap(
        self, ref_or_uri: str | Mapping[str, Any] | ShmFrameRef
    ) -> np.memmap:
        """Resolve ``ref_or_uri`` to a read-only zero-copy ``numpy.memmap`` RGB array."""
        fid, path, _ = self._parse_ref(ref_or_uri)
        if fid is not None:
            npy_path, _, _ = self._paths_for_id(fid)
            if npy_path.is_file():
                return np.load(str(npy_path), mmap_mode="r", allow_pickle=False)
        if path is not None and path.suffix == ".npy" and path.is_file():
            return np.load(str(path), mmap_mode="r", allow_pickle=False)
        if path is not None and path.suffix == ".png":
            sibling_npy = path.with_suffix(".npy")
            if sibling_npy.is_file():
                return np.load(str(sibling_npy), mmap_mode="r", allow_pickle=False)
        raise KeyError(f"unknown shared-memory frame {ref_or_uri!r}")

    def resolve_rgb(
        self, ref_or_uri: str | Mapping[str, Any] | ShmFrameRef
    ) -> np.ndarray:
        """Resolve ``ref_or_uri`` to an ``HxWx3`` ``uint8`` RGB array (``np.memmap`` when ``.npy`` exists)."""
        fid, path, opts = self._parse_ref(ref_or_uri)
        arr: np.ndarray | None = None
        if fid is not None:
            npy_path, png_path, _ = self._paths_for_id(fid)
            if npy_path.is_file():
                arr = np.load(str(npy_path), mmap_mode="r", allow_pickle=False)
            elif png_path.is_file():
                arr = decode_bytes_to_rgb(png_path.read_bytes())
        if arr is None and path is not None and path.is_file():
            if path.suffix == ".npy":
                arr = np.load(str(path), mmap_mode="r", allow_pickle=False)
            else:
                sibling_npy = path.with_suffix(".npy")
                if sibling_npy.is_file():
                    arr = np.load(str(sibling_npy), mmap_mode="r", allow_pickle=False)
                else:
                    arr = decode_bytes_to_rgb(path.read_bytes())
        if arr is None:
            raise KeyError(f"unknown shared-memory frame {ref_or_uri!r}")
        max_side = opts.get("max_side")
        if max_side is not None:
            return resize_rgb_array(arr, int(max_side))
        return arr

    def resolve_file_url(
        self, ref_or_uri: str | Mapping[str, Any] | ShmFrameRef
    ) -> str:
        """Return a ``file:///...png`` URL for local vLLM ``--allowed-local-media-path``."""
        fid, path, _ = self._parse_ref(ref_or_uri)
        if fid is None:
            if path is not None and path.suffix == ".png" and path.is_file():
                return path.resolve().as_uri()
            raise KeyError(f"unknown shared-memory frame {ref_or_uri!r}")
        npy_path, png_path, _ = self._paths_for_id(fid)
        if not png_path.is_file():
            if not npy_path.is_file():
                raise KeyError(f"unknown shared-memory frame_ref {fid!r}")
            arr = np.load(str(npy_path), mmap_mode="r", allow_pickle=False)
            _atomic_write_bytes(png_path, encode_png_stdlib(arr))
        return png_path.resolve().as_uri()

    def exists(self, ref_or_uri: str | Mapping[str, Any] | ShmFrameRef) -> bool:
        """Return True if the referenced frame exists in ``ShmMediaStore``."""
        try:
            fid, path, _ = self._parse_ref(ref_or_uri)
        except (TypeError, ValueError):
            return False
        if fid is not None:
            npy_path, png_path, _ = self._paths_for_id(fid)
            if npy_path.is_file() or png_path.is_file():
                return True
        if path is not None and path.is_file():
            return True
        return False

    def remove(self, ref_or_uri: str | Mapping[str, Any] | ShmFrameRef) -> bool:
        """Delete the stored ``.npy``, ``.png``, and ``.json`` files for a frame."""
        fid, path, _ = self._parse_ref(ref_or_uri)
        removed = False
        with self._lock:
            if fid is not None:
                for p in self._paths_for_id(fid):
                    if p.is_file():
                        p.unlink(missing_ok=True)
                        removed = True
            elif (
                path is not None and path.is_file() and path.is_relative_to(self._root)
            ):
                path.unlink(missing_ok=True)
                removed = True
        return removed

    def cleanup(
        self,
        *,
        max_age_s: float | None = None,
        max_bytes: int | None = None,
        remove_all: bool = False,
    ) -> dict[str, int]:
        """Evict expired, over-budget, or all frames under this store root."""
        removed_frames = 0
        removed_files = 0
        freed_bytes = 0
        if not self._root.is_dir():
            return {
                "removed_frames": 0,
                "removed_files": 0,
                "freed_bytes": 0,
            }

        now = time.time()
        with self._lock:
            grouped: dict[str, list[Path]] = {}
            for entry in sorted(self._root.iterdir()):
                if entry.is_file() and not entry.name.startswith("."):
                    grouped.setdefault(entry.stem, []).append(entry)

            entries: list[tuple[float, str, list[Path], int]] = []
            for fid, files in grouped.items():
                mtime = max(f.stat().st_mtime for f in files)
                size = sum(f.stat().st_size for f in files)
                entries.append((mtime, fid, files, size))
            entries.sort(key=lambda item: item[0])

            def _drop(files: list[Path], size: int) -> None:
                nonlocal removed_frames, removed_files, freed_bytes
                for f in files:
                    try:
                        f.unlink(missing_ok=True)
                        removed_files += 1
                    except OSError:
                        pass
                removed_frames += 1
                freed_bytes += size

            if remove_all:
                for _, _, files, size in entries:
                    _drop(files, size)
                return {
                    "removed_frames": removed_frames,
                    "removed_files": removed_files,
                    "freed_bytes": freed_bytes,
                }

            kept: list[tuple[float, str, list[Path], int]] = []
            for mtime, fid, files, size in entries:
                if max_age_s is not None and (now - mtime) >= float(max_age_s):
                    _drop(files, size)
                else:
                    kept.append((mtime, fid, files, size))

            if max_bytes is not None:
                budget = max(0, int(max_bytes))
                total = sum(item[3] for item in kept)
                for _, _, files, size in kept:
                    if total <= budget:
                        break
                    _drop(files, size)
                    total -= size

        return {
            "removed_frames": removed_frames,
            "removed_files": removed_files,
            "freed_bytes": freed_bytes,
        }

    def stats(self) -> dict[str, Any]:
        """Return current frame count and disk occupancy under ``/dev/shm``."""
        if not self._root.is_dir():
            return {"root": str(self._root), "frame_count": 0, "total_bytes": 0}
        stems: set[str] = set()
        total_bytes = 0
        for entry in self._root.iterdir():
            if entry.is_file() and not entry.name.startswith("."):
                if entry.suffix in {".npy", ".png", ".json"}:
                    stems.add(entry.stem)
                total_bytes += entry.stat().st_size
        return {
            "root": str(self._root),
            "frame_count": len(stems),
            "total_bytes": total_bytes,
        }


def get_default_shm_store() -> ShmMediaStore:
    """Return a ``ShmMediaStore`` using ``RUAINFER_SHM_MEDIA_ROOT`` or ``/dev/shm/ruainfer/media``."""
    return ShmMediaStore()
