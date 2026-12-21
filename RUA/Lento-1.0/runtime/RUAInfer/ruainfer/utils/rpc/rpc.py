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

"""Lightweight dual-codec HTTP and Unix Domain Socket RPC server and client."""

from __future__ import annotations

import inspect
import json
import os
import socketserver
import threading
import urllib.parse
from collections.abc import Callable, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal

import httpx

from ruainfer.core.errors import CodecError, RpcError
from ruainfer.utils.rpc.codec import (
    JSON_CONTENT_TYPE,
    MSGPACK_CONTENT_TYPE,
    ShmArena,
    ShmReaderCache,
    decode_payload,
    encode_payload,
    is_shm_available,
    negotiate_accept_content_type,
    normalize_content_type,
)

DEFAULT_TIMEOUT_S = 30.0
MAX_BODY_BYTES = 128 * 1024 * 1024
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

RpcHandler = Callable[..., Any]
GetHandler = Callable[[], tuple[int, dict[str, Any]]]


def is_same_host_url(url: str) -> bool:
    """Return True if ``url`` targets loopback TCP or a local Unix domain socket."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme in {"unix", "http+unix"}:
        return True
    hostname = (parsed.hostname or "").lower()
    return hostname in _LOOPBACK_HOSTS


def split_unix_url(url: str) -> tuple[str, str]:
    """Return ``(socket_path, base_path)`` for a ``unix://`` URL."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme == "unix":
        return parsed.path, ""
    if parsed.scheme == "http+unix":
        sock_path = urllib.parse.unquote(parsed.netloc)
        return sock_path, parsed.path.rstrip("/")
    raise ValueError(f"not a unix URL: {url!r}")


_split_unix_url = split_unix_url


class _RpcHttpRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler serving ``GET /health``, ``POST /rpc``, and ``POST /``."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def address_string(self) -> str:
        if isinstance(self.client_address, str) or not self.client_address:
            return "unix"
        return str(self.client_address[0])

    def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_error_payload(
        self,
        status: int,
        content_type: str,
        *,
        code: str,
        message: str,
    ) -> None:
        body = encode_payload(
            {"error": {"code": code, "message": message}},
            content_type,
        )
        self._send_bytes(status, content_type, body)

    def do_GET(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        server: _BaseRpcHttpServer = self.server  # type: ignore[assignment]
        if path == "/health":
            payload = server.health_payload()
            body = json.dumps(payload).encode("utf-8")
            self._send_bytes(200, JSON_CONTENT_TYPE, body)
            return
        get_handler = server.get_routes.get(path)
        if get_handler is not None:
            status, payload = get_handler()
            body = json.dumps(payload).encode("utf-8")
            self._send_bytes(status, JSON_CONTENT_TYPE, body)
            return
        self._send_error_payload(
            404,
            JSON_CONTENT_TYPE,
            code="not_found",
            message=f"unknown path {path!r}",
        )

    def do_POST(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        server: _BaseRpcHttpServer = self.server  # type: ignore[assignment]
        if path not in {"/rpc", "/"}:
            self._send_error_payload(
                404,
                JSON_CONTENT_TYPE,
                code="not_found",
                message=f"unknown RPC path {path!r}",
            )
            return

        try:
            req_ctype = normalize_content_type(self.headers.get("Content-Type"))
        except CodecError as exc:
            self._send_error_payload(
                415,
                JSON_CONTENT_TYPE,
                code="unsupported_media_type",
                message=str(exc),
            )
            return

        resp_ctype = negotiate_accept_content_type(
            self.headers.get("Accept"), default=req_ctype
        )

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_error_payload(
                400,
                resp_ctype,
                code="bad_request",
                message="invalid Content-Length header",
            )
            return
        if content_length < 0 or content_length > MAX_BODY_BYTES:
            self._send_error_payload(
                413,
                resp_ctype,
                code="payload_too_large",
                message=f"request exceeds max size {MAX_BODY_BYTES}",
            )
            return

        raw_body = self.rfile.read(content_length) if content_length > 0 else b""
        try:
            request = decode_payload(raw_body, req_ctype, shm_reader=server.shm_reader)
        except CodecError as exc:
            self._send_error_payload(
                400, resp_ctype, code="decode_error", message=str(exc)
            )
            return

        if not isinstance(request, Mapping) or not isinstance(
            request.get("method"), str
        ):
            self._send_error_payload(
                400,
                resp_ctype,
                code="invalid_request",
                message="RPC payload must be a mapping containing string 'method'",
            )
            return

        method = request["method"]
        args = request.get("args", ())
        kwargs = request.get("kwargs", {})
        if not isinstance(args, (list, tuple)) or not isinstance(kwargs, Mapping):
            self._send_error_payload(
                400,
                resp_ctype,
                code="invalid_request",
                message="'args' must be a list and 'kwargs' must be a mapping",
            )
            return

        handler = server.handlers.get(method)
        if handler is None:
            self._send_error_payload(
                404,
                resp_ctype,
                code="method_not_found",
                message=f"unknown RPC method {method!r}",
            )
            return

        try:
            sig = inspect.signature(handler)
        except (TypeError, ValueError):
            sig = None
        if sig is not None:
            try:
                sig.bind(*args, **kwargs)
            except TypeError as exc:
                self._send_error_payload(
                    400, resp_ctype, code="invalid_arguments", message=str(exc)
                )
                return

        try:
            result = handler(*args, **kwargs)
        except ValueError as exc:
            self._send_error_payload(
                400, resp_ctype, code="invalid_arguments", message=str(exc)
            )
            return
        except RpcError as exc:
            self._send_error_payload(
                exc.status_code or 500, resp_ctype, code=exc.code, message=str(exc)
            )
            return
        except Exception as exc:
            self._send_error_payload(
                500,
                resp_ctype,
                code="internal_error",
                message=f"{type(exc).__name__}: {exc}",
            )
            return

        try:
            encoded = encode_payload(
                {"result": result},
                resp_ctype,
                shm_arena=(
                    server.shm_arena if resp_ctype == MSGPACK_CONTENT_TYPE else None
                ),
            )
        except CodecError as exc:
            self._send_error_payload(
                500, resp_ctype, code="encode_error", message=str(exc)
            )
            return
        self._send_bytes(200, resp_ctype, encoded)


class _BaseRpcHttpServer:
    """Shared state mixin for TCP and Unix stream RPC servers."""

    role: str
    handlers: dict[str, RpcHandler]
    get_routes: dict[str, GetHandler]
    shm_reader: ShmReaderCache
    shm_arena: ShmArena | None
    health_callback: Callable[[], dict[str, Any]] | None

    def health_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": True,
            "role": self.role,
            "methods": sorted(self.handlers),
            "codecs": [JSON_CONTENT_TYPE, MSGPACK_CONTENT_TYPE],
        }
        if self.health_callback is not None:
            payload.update(self.health_callback())
        return payload


class _NoDelayHandler(_RpcHttpRequestHandler):
    # Small role replies write headers and payload separately on a persistent
    # connection. StreamRequestHandler applies TCP_NODELAY to each socket.
    disable_nagle_algorithm = True


class _TcpRpcServer(ThreadingHTTPServer, _BaseRpcHttpServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        role: str,
        handlers: dict[str, RpcHandler],
        get_routes: dict[str, GetHandler],
        shm_reader: ShmReaderCache,
        shm_arena: ShmArena | None,
        health_callback: Callable[[], dict[str, Any]] | None,
    ) -> None:
        self.role = role
        self.handlers = handlers
        self.get_routes = get_routes
        self.shm_reader = shm_reader
        self.shm_arena = shm_arena
        self.health_callback = health_callback
        super().__init__(server_address, _RpcHttpRequestHandler)


if hasattr(socketserver, "UnixStreamServer"):

    class _UnixRpcServer(
        socketserver.ThreadingMixIn,
        socketserver.UnixStreamServer,
        _BaseRpcHttpServer,
    ):
        daemon_threads = True
        server_name = "localhost"
        server_port = 0

        def __init__(
            self,
            socket_path: str,
            role: str,
            handlers: dict[str, RpcHandler],
            get_routes: dict[str, GetHandler],
            shm_reader: ShmReaderCache,
            shm_arena: ShmArena | None,
            health_callback: Callable[[], dict[str, Any]] | None,
        ) -> None:
            self.role = role
            self.handlers = handlers
            self.get_routes = get_routes
            self.shm_reader = shm_reader
            self.shm_arena = shm_arena
            self.health_callback = health_callback
            super().__init__(socket_path, _RpcHttpRequestHandler)

else:  # pragma: no cover - Windows fallback
    _UnixRpcServer = None  # type: ignore[misc,assignment]


class RpcServer:
    """Lightweight HTTP/UDS RPC server supporting JSON and MsgPack + SHM."""

    def __init__(
        self,
        *,
        role: str = "custom",
        host: str = "127.0.0.1",
        port: int = 0,
        unix_socket: str | Path | None = None,
        enable_shm_responses: bool = False,
        health_callback: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self.role = role
        self.host = host
        self.port = port
        self.tcp_nodelay = False
        self.unix_socket = str(unix_socket) if unix_socket is not None else None
        self._handlers: dict[str, RpcHandler] = {}
        self._get_routes: dict[str, GetHandler] = {}
        self._shm_reader = ShmReaderCache()
        self._shm_arena = ShmArena() if enable_shm_responses else None
        self._health_callback = health_callback
        self._httpd: _TcpRpcServer | _UnixRpcServer | None = None
        self._thread: threading.Thread | None = None

    def register(self, method: str, handler: RpcHandler) -> None:
        """Register an RPC method handler."""
        self._handlers[method] = handler

    def register_many(self, mapping: Mapping[str, RpcHandler]) -> None:
        """Register multiple RPC method handlers."""
        for method, handler in mapping.items():
            self.register(method, handler)

    def register_get(self, path: str, handler: GetHandler) -> None:
        """Register an additional HTTP GET JSON route."""
        self._get_routes[path] = handler

    @property
    def url(self) -> str:
        """Return the bound base URL for this server."""
        if self.unix_socket is not None:
            return f"unix://{self.unix_socket}"
        if self._httpd is not None:
            bound_host, bound_port = self._httpd.server_address[:2]
            return f"http://{bound_host}:{bound_port}"
        return f"http://{self.host}:{self.port}"

    def start(self) -> RpcServer:
        """Start the RPC server in a background daemon thread."""
        if self._httpd is not None:
            return self
        if self.unix_socket is not None:
            if _UnixRpcServer is None:
                raise RuntimeError("Unix domain sockets are not supported on this OS")
            sock_path = Path(self.unix_socket)
            sock_path.parent.mkdir(parents=True, exist_ok=True)
            if sock_path.exists():
                sock_path.unlink()
            self._httpd = _UnixRpcServer(
                str(sock_path),
                self.role,
                self._handlers,
                self._get_routes,
                self._shm_reader,
                self._shm_arena,
                self._health_callback,
            )
        else:
            self._httpd = _TcpRpcServer(
                (self.host, self.port),
                self.role,
                self._handlers,
                self._get_routes,
                self._shm_reader,
                self._shm_arena,
                self._health_callback,
            )
            if self.tcp_nodelay:
                self._httpd.RequestHandlerClass = _NoDelayHandler
            self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            name=f"ruainfer-rpc-{self.role}",
            daemon=True,
        )
        self._thread.start()
        return self

    def serve_forever(self) -> None:
        """Start if needed and block until shutdown."""
        if self._httpd is None:
            self.start()
        if self._thread is not None:
            self._thread.join()

    def stop(self) -> None:
        """Shut down the server, clean up SHM resources, and unlink UDS socket."""
        httpd, self._httpd = self._httpd, None
        thread, self._thread = self._thread, None
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
        self._shm_reader.close()
        if self._shm_arena is not None:
            self._shm_arena.close()
        if self.unix_socket is not None:
            try:
                os.unlink(self.unix_socket)
            except FileNotFoundError:
                pass
            except OSError:
                pass

    def __enter__(self) -> RpcServer:
        return self.start()

    def __exit__(self, *_: object) -> None:
        self.stop()


class RpcClient:
    """Persistent HTTP/UDS RPC client with JSON / MsgPack + ``/dev/shm`` support."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        codec: Literal["auto", "msgpack", "json"] = "auto",
        enable_shm: bool | None = None,
        shm_threshold_bytes: int = 64 * 1024,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.codec = codec
        if codec not in {"auto", "msgpack", "json"}:
            raise ValueError(
                f"invalid codec {codec!r}; expected auto, msgpack, or json"
            )

        self._same_host = is_same_host_url(self.base_url)
        if enable_shm is None:
            self._enable_shm = self._same_host and is_shm_available()
        else:
            self._enable_shm = bool(enable_shm) and self._same_host

        self._shm_arena = (
            ShmArena(threshold_bytes=shm_threshold_bytes) if self._enable_shm else None
        )
        self._shm_reader = ShmReaderCache() if self._same_host else None
        self._prefer_msgpack = codec in {"auto", "msgpack"}
        self._lock = threading.Lock()

        parsed = urllib.parse.urlsplit(self.base_url)
        if parsed.scheme in {"unix", "http+unix"}:
            sock_path, base_path = split_unix_url(self.base_url)
            transport = httpx.HTTPTransport(uds=sock_path)
            self._client = httpx.Client(
                base_url=f"http://localhost{base_path}",
                transport=transport,
                timeout=self.timeout_s,
                trust_env=False,
            )
        else:
            self._client = httpx.Client(
                base_url=self.base_url,
                timeout=self.timeout_s,
                trust_env=not self._same_host,
            )

    def _active_content_type(self) -> str:
        with self._lock:
            return MSGPACK_CONTENT_TYPE if self._prefer_msgpack else JSON_CONTENT_TYPE

    def health(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        """Query ``GET /health`` on the target endpoint."""
        try:
            resp = self._client.get("/health", timeout=timeout_s or self.timeout_s)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            raise RpcError("health", f"health check failed: {exc}") from exc
        if not isinstance(data, dict):
            raise RpcError("health", "health endpoint returned non-dict JSON")
        return data

    def call(
        self,
        method: str,
        *,
        timeout_s: float | None = None,
        **kwargs: Any,
    ) -> Any:
        """Invoke a remote RPC method via ``POST /rpc``.

        Args:
            method: Namespaced RPC method name (e.g. ``"grounder.ground"``).
            timeout_s: Optional per-call timeout override in seconds.
            **kwargs: Method keyword arguments.

        Returns:
            Decoded ``result`` field from the server response.

        Raises:
            RpcError: On transport, codec, or remote execution error.
        """
        payload = {"method": method, "kwargs": kwargs}
        ctype = self._active_content_type()
        req_timeout = timeout_s if timeout_s is not None else self.timeout_s

        resp = self._send_rpc(method, payload, ctype, req_timeout)
        if (
            resp.status_code == 415
            and self.codec == "auto"
            and ctype == MSGPACK_CONTENT_TYPE
        ):
            with self._lock:
                self._prefer_msgpack = False
            ctype = JSON_CONTENT_TYPE
            resp = self._send_rpc(method, payload, ctype, req_timeout)

        resp_ctype = normalize_content_type(resp.headers.get("Content-Type"))
        try:
            decoded = decode_payload(
                resp.content, resp_ctype, shm_reader=self._shm_reader
            )
        except CodecError as exc:
            raise RpcError(
                method,
                f"invalid response payload: {exc}",
                code="decode_error",
                status_code=resp.status_code,
            ) from exc

        if isinstance(decoded, Mapping) and "error" in decoded and decoded["error"]:
            err = decoded["error"]
            if isinstance(err, Mapping):
                raise RpcError(
                    method,
                    str(err.get("message", "remote error")),
                    code=str(err.get("code", "rpc_error")),
                    status_code=resp.status_code,
                )
            raise RpcError(method, str(err), status_code=resp.status_code)

        if resp.status_code >= 400:
            raise RpcError(
                method,
                f"HTTP {resp.status_code}",
                code="http_error",
                status_code=resp.status_code,
            )

        if not isinstance(decoded, Mapping) or "result" not in decoded:
            raise RpcError(
                method,
                "response missing 'result' field",
                code="invalid_response",
                status_code=resp.status_code,
            )
        return decoded["result"]

    def _send_rpc(
        self,
        method: str,
        payload: Mapping[str, Any],
        content_type: str,
        timeout_s: float,
    ) -> httpx.Response:
        body = encode_payload(
            payload,
            content_type,
            shm_arena=self._shm_arena if content_type == MSGPACK_CONTENT_TYPE else None,
        )
        headers = {
            "Content-Type": content_type,
            "Accept": content_type,
        }
        try:
            return self._client.post(
                "/rpc",
                content=body,
                headers=headers,
                timeout=timeout_s,
            )
        except httpx.HTTPError as exc:
            raise RpcError(
                method, f"HTTP request failed: {exc}", code="transport_error"
            ) from exc

    def close(self) -> None:
        """Close the HTTP client and release any shared-memory arenas."""
        self._client.close()
        if self._shm_arena is not None:
            self._shm_arena.close()
        if self._shm_reader is not None:
            self._shm_reader.close()

    def __enter__(self) -> RpcClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
