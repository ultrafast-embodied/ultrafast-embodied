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

"""Dual-codec wire serialization for JSON and ``vnd.ruainfer.msgpack.v1``.

Supports:
- ``application/json`` with clean base64 (or list) ndarray encoding
- ``application/vnd.ruainfer.msgpack.v1`` with raw-byte ndarray sentinel dicts
  and optional same-host ``/dev/shm`` zero-copy shared-memory handles
"""

from __future__ import annotations

import atexit
import base64
import json
import math
import mmap
import os
import threading
import uuid
import weakref
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import msgpack
import numpy as np

from ruainfer.core.errors import CodecError

JSON_CONTENT_TYPE = "application/json"
MSGPACK_CONTENT_TYPE = "application/vnd.ruainfer.msgpack.v1"

SHM_DIR = Path("/dev/shm")
SHM_PREFIX = "ruainfer_shm_"
DEFAULT_SHM_SLOT_BYTES = 4 * 1024 * 1024  # 4 MiB per rotating slot
DEFAULT_SHM_NUM_SLOTS = 8
DEFAULT_SHM_THRESHOLD_BYTES = 64 * 1024  # 64 KiB


def _unlink_path(path_str: str) -> None:
    try:
        os.unlink(path_str)
    except FileNotFoundError:
        pass
    except OSError:
        pass


def _validate_shm_name(name: str) -> Path:
    if not name or "/" in name or "\\" in name or name in {".", ".."} or ".." in name:
        raise CodecError(f"unsafe shared-memory handle name: {name!r}")
    return SHM_DIR / name


def is_shm_available() -> bool:
    """Return True if ``/dev/shm`` exists and is writable by the current process."""
    return SHM_DIR.is_dir() and os.access(SHM_DIR, os.W_OK | os.X_OK)


class ShmArena:
    """Thread-safe rotating mmap arena in ``/dev/shm`` for zero-copy arrays."""

    def __init__(
        self,
        *,
        slot_bytes: int = DEFAULT_SHM_SLOT_BYTES,
        num_slots: int = DEFAULT_SHM_NUM_SLOTS,
        threshold_bytes: int = DEFAULT_SHM_THRESHOLD_BYTES,
    ) -> None:
        if slot_bytes <= 0 or num_slots <= 0:
            raise ValueError("slot_bytes and num_slots must be positive")
        self._slot_bytes = int(slot_bytes)
        self._num_slots = int(num_slots)
        self._threshold_bytes = max(0, int(threshold_bytes))
        self._total_bytes = self._slot_bytes * self._num_slots
        self._lock = threading.Lock()
        self._next_slot = 0
        self._fd: int | None = None
        self._mm: mmap.mmap | None = None
        self._filename: str | None = None
        self._path: Path | None = None
        self._finalizer: weakref.finalize | None = None
        self._closed = False

    def _ensure_open(self) -> None:
        if self._mm is not None:
            return
        if self._closed:
            raise CodecError("ShmArena is already closed")
        filename = f"{SHM_PREFIX}{os.getpid()}_{uuid.uuid4().hex[:8]}.bin"
        path = SHM_DIR / filename
        fd = os.open(str(path), os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.ftruncate(fd, self._total_bytes)
            mm = mmap.mmap(fd, self._total_bytes, access=mmap.ACCESS_WRITE)
        except Exception:
            os.close(fd)
            _unlink_path(str(path))
            raise
        self._fd = fd
        self._mm = mm
        self._filename = filename
        self._path = path
        self._finalizer = weakref.finalize(self, _unlink_path, str(path))
        atexit.register(_unlink_path, str(path))

    @property
    def filename(self) -> str | None:
        """Return the active backing filename in ``/dev/shm`` if opened."""
        return self._filename

    def can_fit(self, array: np.ndarray) -> bool:
        """Return whether ``array`` is eligible for zero-copy placement."""
        if not isinstance(array, np.ndarray):
            return False
        if array.dtype.hasobject or array.dtype.fields is not None:
            return False
        return (
            array.nbytes >= self._threshold_bytes
            and array.nbytes <= self._slot_bytes
            and is_shm_available()
        )

    def write_array(self, array: np.ndarray) -> dict[str, Any]:
        """Write ``array`` into the next slot and return a ``__shm__`` descriptor."""
        if array.dtype.hasobject or array.dtype.fields is not None:
            raise CodecError("object and structured arrays are not supported in SHM")
        contiguous = np.ascontiguousarray(array)
        if contiguous.nbytes > self._slot_bytes:
            raise CodecError(
                f"array size {contiguous.nbytes} exceeds SHM slot size {self._slot_bytes}"
            )
        with self._lock:
            self._ensure_open()
            assert self._mm is not None and self._filename is not None
            slot = self._next_slot
            self._next_slot = (self._next_slot + 1) % self._num_slots
            offset = slot * self._slot_bytes
            dst = np.ndarray(
                contiguous.shape,
                dtype=contiguous.dtype,
                buffer=self._mm,
                offset=offset,
            )
            np.copyto(dst, contiguous)
            return {
                "__shm__": True,
                "name": self._filename,
                "offset": int(offset),
                "nbytes": int(contiguous.nbytes),
                "shape": [int(dim) for dim in contiguous.shape],
                "dtype": str(contiguous.dtype),
            }

    def close(self) -> None:
        """Unmap, close, and unlink the backing ``/dev/shm`` file."""
        with self._lock:
            self._closed = True
            mm, self._mm = self._mm, None
            fd, self._fd = self._fd, None
            path, self._path = self._path, None
            self._filename = None
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass
            if fd is not None:
                try:
                    os.close(fd)
                except Exception:
                    pass
            if path is not None:
                _unlink_path(str(path))
            if self._finalizer is not None:
                self._finalizer.detach()
                self._finalizer = None


class ShmReaderCache:
    """Bounded LRU cache of read-only ``/dev/shm`` mmaps for zero-copy reads."""

    def __init__(self, *, max_entries: int = 32) -> None:
        self._max_entries = max(1, int(max_entries))
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, tuple[int, mmap.mmap, int]] = OrderedDict()

    def read_array(self, desc: Mapping[str, Any]) -> np.ndarray:
        """Read a numpy array described by a ``{"__shm__": True, ...}`` sentinel."""
        name = desc.get("name")
        if not isinstance(name, str):
            raise CodecError("SHM descriptor missing string 'name'")
        path = _validate_shm_name(name)
        dtype = np.dtype(str(desc["dtype"]))
        if dtype.hasobject or dtype.fields is not None:
            raise CodecError(f"unsupported SHM ndarray dtype: {dtype}")
        shape = [int(dim) for dim in desc["shape"]]
        offset = int(desc.get("offset", 0))
        expected_bytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        nbytes = int(desc.get("nbytes", expected_bytes))
        if nbytes != expected_bytes or offset < 0:
            raise CodecError("invalid SHM descriptor byte bounds")

        with self._lock:
            entry = self._entries.get(name)
            if entry is not None:
                self._entries.move_to_end(name)
                fd, mm, file_size = entry
            else:
                try:
                    fd = os.open(str(path), os.O_RDONLY)
                except OSError as exc:
                    raise CodecError(
                        f"failed to open SHM file {name!r}: {exc}"
                    ) from exc
                try:
                    file_size = os.fstat(fd).st_size
                    mm = mmap.mmap(fd, file_size, access=mmap.ACCESS_READ)
                except Exception as exc:
                    os.close(fd)
                    raise CodecError(
                        f"failed to mmap SHM file {name!r}: {exc}"
                    ) from exc
                self._entries[name] = (fd, mm, file_size)
                while len(self._entries) > self._max_entries:
                    _, (old_fd, old_mm, _) = self._entries.popitem(last=False)
                    try:
                        old_mm.close()
                    except Exception:
                        pass
                    try:
                        os.close(old_fd)
                    except Exception:
                        pass

            if offset + nbytes > file_size:
                raise CodecError(
                    f"SHM slice [{offset}:{offset + nbytes}] exceeds file size {file_size}"
                )
            view = np.ndarray(shape, dtype=dtype, buffer=mm, offset=offset)
            return view.copy()

    def close(self) -> None:
        """Close all cached read-only mmaps and file descriptors."""
        with self._lock:
            entries = list(self._entries.values())
            self._entries.clear()
        for fd, mm, _ in entries:
            try:
                mm.close()
            except Exception:
                pass
            try:
                os.close(fd)
            except Exception:
                pass


def _prepare_wire_value(
    value: Any,
    *,
    binary: bool,
    shm_arena: ShmArena | None,
    json_array_encoding: str,
) -> Any:
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject or value.dtype.fields is not None:
            raise CodecError("object and structured numpy arrays cannot be serialized")
        contiguous = np.ascontiguousarray(value)
        if binary:
            if shm_arena is not None and shm_arena.can_fit(contiguous):
                return shm_arena.write_array(contiguous)
            return {
                "__ndarray__": True,
                "shape": [int(dim) for dim in contiguous.shape],
                "dtype": str(contiguous.dtype),
                "data": contiguous.tobytes(),
            }
        if json_array_encoding == "list":
            return {
                "__ndarray__": True,
                "shape": [int(dim) for dim in contiguous.shape],
                "dtype": str(contiguous.dtype),
                "encoding": "list",
                "data": contiguous.tolist(),
            }
        return {
            "__ndarray__": True,
            "shape": [int(dim) for dim in contiguous.shape],
            "dtype": str(contiguous.dtype),
            "encoding": "base64",
            "data": base64.b64encode(contiguous.tobytes()).decode("ascii"),
        }

    if isinstance(value, np.generic):
        return _prepare_wire_value(
            value.item(),
            binary=binary,
            shm_arena=shm_arena,
            json_array_encoding=json_array_encoding,
        )
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _prepare_wire_value(
            value.to_dict(),
            binary=binary,
            shm_arena=shm_arena,
            json_array_encoding=json_array_encoding,
        )
    if is_dataclass(value) and not isinstance(value, type):
        return {
            f_name: _prepare_wire_value(
                getattr(value, f_name),
                binary=binary,
                shm_arena=shm_arena,
                json_array_encoding=json_array_encoding,
            )
            for f_name in value.__dataclass_fields__
        }
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise CodecError(
                    f"wire mapping keys must be str, got {type(k).__name__}"
                )
            out[k] = _prepare_wire_value(
                v,
                binary=binary,
                shm_arena=shm_arena,
                json_array_encoding=json_array_encoding,
            )
        return out
    if isinstance(value, (list, tuple)):
        return [
            _prepare_wire_value(
                item,
                binary=binary,
                shm_arena=shm_arena,
                json_array_encoding=json_array_encoding,
            )
            for item in value
        ]
    if isinstance(value, float) and not binary and not math.isfinite(value):
        raise CodecError(f"non-finite float {value!r} cannot be encoded as JSON")
    if isinstance(value, (bytes, bytearray)):
        if binary:
            return bytes(value)
        return {
            "__bytes__": True,
            "data": base64.b64encode(bytes(value)).decode("ascii"),
        }
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise CodecError(f"unsupported wire value type: {type(value).__name__}")


def _restore_wire_value(value: Any, *, shm_reader: ShmReaderCache | None = None) -> Any:
    if isinstance(value, Mapping):
        if value.get("__shm__") is True:
            reader = (
                shm_reader if shm_reader is not None else ShmReaderCache(max_entries=1)
            )
            try:
                return reader.read_array(value)
            finally:
                if shm_reader is None:
                    reader.close()

        if "__ndarray__" in value:
            marker = value["__ndarray__"]
            dtype = np.dtype(str(value["dtype"]))
            if dtype.hasobject or dtype.fields is not None:
                raise CodecError(f"unsupported ndarray dtype: {dtype}")
            shape = tuple(int(dim) for dim in value["shape"])
            if marker is True:
                encoding = value.get("encoding")
                raw_data = value["data"]
                if encoding == "list":
                    return np.asarray(raw_data, dtype=dtype).reshape(shape)
                if isinstance(raw_data, (bytes, bytearray)):
                    raw_bytes = bytes(raw_data)
                elif isinstance(raw_data, str):
                    raw_bytes = base64.b64decode(raw_data)
                else:
                    raise CodecError(
                        "ndarray payload 'data' must be bytes or base64 str"
                    )
                return np.frombuffer(raw_bytes, dtype=dtype).reshape(shape).copy()
            if isinstance(marker, (bytes, bytearray)):
                raw_bytes = bytes(marker)
            elif isinstance(marker, str):
                raw_bytes = base64.b64decode(marker)
            else:
                raise CodecError("invalid __ndarray__ payload")
            return np.frombuffer(raw_bytes, dtype=dtype).reshape(shape).copy()

        if value.get("__bytes__") is True and set(value) <= {"__bytes__", "data"}:
            return base64.b64decode(value["data"])

        return {
            str(k): _restore_wire_value(v, shm_reader=shm_reader)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_restore_wire_value(item, shm_reader=shm_reader) for item in value]
    return value


def normalize_content_type(content_type: str | None) -> str:
    """Normalize an HTTP Content-Type header value (stripping parameters)."""
    if not content_type:
        return JSON_CONTENT_TYPE
    base = content_type.split(";", 1)[0].strip().lower()
    if base in {JSON_CONTENT_TYPE, MSGPACK_CONTENT_TYPE}:
        return base
    raise CodecError(f"unsupported Content-Type: {content_type!r}")


def negotiate_accept_content_type(
    accept: str | None, *, default: str = JSON_CONTENT_TYPE
) -> str:
    """Choose response Content-Type from an HTTP Accept header."""
    if not accept:
        return default
    parts = [part.split(";", 1)[0].strip().lower() for part in accept.split(",")]
    for part in parts:
        if part == MSGPACK_CONTENT_TYPE:
            return MSGPACK_CONTENT_TYPE
        if part == JSON_CONTENT_TYPE:
            return JSON_CONTENT_TYPE
        if part in {"*/*", "application/*"}:
            return default
    return default


def encode_payload(
    value: Any,
    content_type: str = MSGPACK_CONTENT_TYPE,
    *,
    shm_arena: ShmArena | None = None,
    json_array_encoding: str = "base64",
) -> bytes:
    """Encode a Python/NumPy payload into JSON or ``vnd.ruainfer.msgpack.v1`` bytes.

    Args:
        value: Arbitrarily nested dict/list/ndarray/dataclass payload.
        content_type: Target MIME content type.
        shm_arena: Optional shared-memory arena for zero-copy msgpack encoding.
        json_array_encoding: ``"base64"`` (default) or ``"list"`` for JSON arrays.

    Returns:
        Serialized wire bytes.
    """
    ctype = normalize_content_type(content_type)
    binary = ctype == MSGPACK_CONTENT_TYPE
    prepared = _prepare_wire_value(
        value,
        binary=binary,
        shm_arena=shm_arena if binary else None,
        json_array_encoding=json_array_encoding,
    )
    if binary:
        return msgpack.packb(prepared, use_bin_type=True)
    return json.dumps(prepared, allow_nan=False).encode("utf-8")


def decode_payload(
    raw: bytes,
    content_type: str = MSGPACK_CONTENT_TYPE,
    *,
    shm_reader: ShmReaderCache | None = None,
) -> Any:
    """Decode JSON or ``vnd.ruainfer.msgpack.v1`` bytes back into Python/NumPy values.

    Args:
        raw: Wire bytes.
        content_type: Source MIME content type.
        shm_reader: Optional shared-memory mmap cache for zero-copy reads.

    Returns:
        Decoded Python object graph with hydrated ``np.ndarray`` instances.

    Raises:
        CodecError: If deserialization or SHM validation fails.
    """
    ctype = normalize_content_type(content_type)
    try:
        if ctype == MSGPACK_CONTENT_TYPE:
            unpacked = msgpack.unpackb(raw, raw=False, strict_map_key=False)
        else:
            unpacked = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise CodecError(f"failed to decode {ctype} payload: {exc}") from exc
    return _restore_wire_value(unpacked, shm_reader=shm_reader)
