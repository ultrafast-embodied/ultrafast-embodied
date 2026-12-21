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

"""Process supervisor with short IPC ``TMPDIR``, parent-watch, and pgid lifecycle."""

from __future__ import annotations

import logging
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from ruainfer.utils.rpc import is_same_host_url, split_unix_url

logger = logging.getLogger("ruainfer.supervisor")

UNIX_SOCKET_MAX_PATH_BYTES = 108


def create_short_ipc_dir(
    *,
    prefix: str = "ruainfer-",
    base_dir: str | Path = "/tmp",
) -> tempfile.TemporaryDirectory[str]:
    """Create a short temporary directory so Unix IPC sockets stay under 108 bytes.

    PyTorch symmetric-memory and vLLM IPC channels append socket suffixes to
    ``TMPDIR`` and ``VLLM_RPC_BASE_PATH``, failing on long shared-disk paths.
    """
    base = Path(base_dir)
    if not base.is_dir():
        base = Path(tempfile.gettempdir())
    return tempfile.TemporaryDirectory(prefix=prefix, dir=str(base))


def apply_short_ipc_env(
    env: Mapping[str, str],
    ipc_dir: str | Path,
) -> dict[str, str]:
    """Return a copy of ``env`` with short ``TMPDIR`` and ``VLLM_RPC_BASE_PATH``."""
    out = dict(env)
    ipc_str = str(ipc_dir)
    out["TMPDIR"] = ipc_str
    out["VLLM_RPC_BASE_PATH"] = ipc_str
    return out


def watch_parent_death(on_death: Callable[[], None]) -> threading.Thread:
    """Invoke ``on_death()`` from a daemon thread when ``stdin`` reaches EOF."""

    def _watch() -> None:
        try:
            fd = sys.stdin.fileno()
            while os.read(fd, 4096):
                pass
        except Exception:
            pass
        on_death()

    thread = threading.Thread(target=_watch, name="ruainfer-parent-watch", daemon=True)
    thread.start()
    return thread


def pick_free_port(host: str = "127.0.0.1") -> int:
    """Return an ephemeral unused TCP port on ``host``."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def check_port_free(host: str, port: int) -> None:
    """Raise ``RuntimeError`` if ``host:port`` is already bound."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError as exc:
            raise RuntimeError(
                f"Port {host}:{port} is already in use; refusing to collide"
            ) from exc


def process_identity(pid: int) -> dict[str, Any] | None:
    """Read ``(pid, pgid, start_ticks, cmdline)`` from ``/proc/<pid>`` on Linux."""
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text(
            encoding="utf-8", errors="replace"
        )
        fields = stat_text.rsplit(")", 1)[1].split()
        state = fields[0]
        if state == "Z":
            return None
        pgid = int(fields[2])
        start_ticks = fields[19]
        cmdline = (
            Path(f"/proc/{pid}/cmdline")
            .read_bytes()
            .replace(b"\0", b" ")
            .decode(errors="replace")
            .strip()
        )
        return {
            "pid": int(pid),
            "pgid": pgid,
            "start_ticks": start_ticks,
            "cmdline": cmdline,
        }
    except (FileNotFoundError, ProcessLookupError, IndexError, ValueError, OSError):
        return None


def list_pgid_pids(pgid: int) -> list[int]:
    """Return live (non-zombie) PIDs belonging to process group ``pgid`` via ``/proc``."""
    proc_root = Path("/proc")
    if pgid <= 0 or not proc_root.is_dir():
        return []
    pids: list[int] = []
    try:
        entries = os.listdir(proc_root)
    except OSError:
        return []
    for name in entries:
        if not name.isdigit():
            continue
        try:
            stat_text = (proc_root / name / "stat").read_text(
                encoding="utf-8", errors="replace"
            )
            fields = stat_text.rsplit(")", 1)[1].split()
            if fields[0] != "Z" and int(fields[2]) == pgid:
                pids.append(int(name))
        except (FileNotFoundError, ProcessLookupError, IndexError, ValueError, OSError):
            continue
    return pids


def is_owned_process(entry: Mapping[str, Any]) -> bool:
    """Verify ``pid + pgid + start_ticks + cmdline`` ownership before signaling."""
    raw_pid = entry.get("pid")
    raw_pgid = entry.get("pgid")
    expected_ticks = entry.get("start_ticks")
    if raw_pid is None or raw_pgid is None or not expected_ticks:
        return False
    try:
        pid = int(raw_pid)
        expected_pgid = int(raw_pgid)
    except (TypeError, ValueError):
        return False

    actual = process_identity(pid)
    if actual is None:
        return False
    if str(actual.get("start_ticks", "")) != str(expected_ticks):
        return False
    actual_pgid = actual.get("pgid")
    if actual_pgid is None or int(actual_pgid) != expected_pgid:
        return False

    cmdline = str(actual.get("cmdline", ""))
    match_token = entry.get("match_token")
    raw_markers = entry.get("cmdline_markers")
    markers = (
        [raw_markers]
        if isinstance(raw_markers, str)
        else [str(m) for m in (raw_markers or ()) if m]
    )
    port = entry.get("port")
    is_serve_role = "--serve-role" in cmdline or bool(entry.get("serve_role"))

    check_port_flag = port is not None and not is_serve_role and not markers
    has_cmdline_check = bool(match_token) or bool(markers) or check_port_flag
    if not has_cmdline_check:
        return False

    if match_token and str(match_token) not in cmdline:
        return False
    if markers and not all(marker in cmdline for marker in markers):
        return False
    if check_port_flag:
        if f"--port {port}" not in cmdline and f"--port={port}" not in cmdline:
            return False
    return True


def _signal_process_group(pgid: int, pid: int, sig: int) -> None:
    """Send ``sig`` to process group ``pgid`` (guarded against self-signaling)."""
    try:
        self_pgrp = os.getpgrp()
    except OSError:
        self_pgrp = -1
    if pgid > 0 and pgid != self_pgrp:
        try:
            os.killpg(pgid, sig)
            return
        except ProcessLookupError:
            return
        except PermissionError:
            pass
    if pid > 0 and pid != os.getpid():
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass


def stop_owned_processes(
    entries: list[Mapping[str, Any]],
    *,
    timeout_s: float = 15.0,
    force: bool = False,
) -> dict[str, list[int]]:
    """Gracefully terminate verified owned process groups in reverse startup order."""
    stopped: list[tuple[Mapping[str, Any], int, int]] = []
    refused: list[int] = []
    initial_sig = signal.SIGKILL if force else signal.SIGTERM

    for entry in reversed(entries):
        raw_pid = entry.get("pid")
        pid_int = int(raw_pid) if raw_pid is not None else -1
        if not is_owned_process(entry):
            if raw_pid is not None:
                refused.append(pid_int)
            continue
        pgid = int(entry["pgid"])
        _signal_process_group(pgid, pid_int, initial_sig)
        stopped.append((entry, pid_int, pgid))

    if not force and stopped:
        deadline = time.monotonic() + max(0.0, timeout_s)
        while time.monotonic() < deadline:
            if not any(
                is_owned_process(e) or bool(list_pgid_pids(pgid))
                for e, _, pgid in stopped
            ):
                break
            time.sleep(0.1)

    for entry, pid_int, pgid in stopped:
        if is_owned_process(entry) or bool(list_pgid_pids(pgid)):
            _signal_process_group(pgid, pid_int, signal.SIGKILL)

    if stopped:
        kill_deadline = time.monotonic() + 2.0
        while time.monotonic() < kill_deadline:
            if not any(
                is_owned_process(e) or bool(list_pgid_pids(pgid))
                for e, _, pgid in stopped
            ):
                break
            time.sleep(0.05)

    return {
        "stopped_owned_pids": [pid_int for _, pid_int, _ in stopped],
        "absent_or_identity_mismatch_pids": refused,
    }


@dataclass
class ProcessSpec:
    """Launch description for a single supervised service process."""

    name: str
    command: list[str]
    env: dict[str, str]
    healthcheck_url: str = ""
    log_path: str | None = None
    cwd: str | None = None
    match_token: str | None = None
    port: int | None = None
    cmdline_markers: list[str] = field(default_factory=list)
    inherit_env: bool = True


class SupervisedProcess:
    """Manage a single child process group with short IPC TMPDIR and parent-watch."""

    def __init__(self, spec: ProcessSpec, *, use_short_ipc: bool = True) -> None:
        self.spec = spec
        self.use_short_ipc = use_short_ipc
        self._ipc_dir: tempfile.TemporaryDirectory[str] | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_file: Any = None
        self._identity: dict[str, Any] | None = None

    @property
    def pid(self) -> int | None:
        """Return child PID if started."""
        return self._proc.pid if self._proc is not None else None

    @property
    def pgid(self) -> int | None:
        """Return child process group ID if started."""
        if self._identity is not None and self._identity.get("pgid") is not None:
            return int(self._identity["pgid"])
        if self._proc is not None:
            return int(self._proc.pid)
        return None

    @property
    def identity(self) -> dict[str, Any] | None:
        """Return recorded ownership metadata for the spawned process."""
        return dict(self._identity) if self._identity is not None else None

    def poll(self) -> int | None:
        """Return exit code if exited, or ``None`` if running or unstarted."""
        return self._proc.poll() if self._proc is not None else None

    def start(self) -> None:
        """Spawn the supervised child process in its own session and process group."""
        if self._proc is not None and self._proc.poll() is None:
            return
        env = (
            {**os.environ, **self.spec.env}
            if self.spec.inherit_env
            else dict(self.spec.env)
        )
        if self.use_short_ipc:
            self._ipc_dir = create_short_ipc_dir(prefix=f"rua-{self.spec.name}-")
            env = apply_short_ipc_env(env, self._ipc_dir.name)
        self._log_file = (
            open(self.spec.log_path, "ab")
            if self.spec.log_path
            else open(os.devnull, "wb")
        )
        self._proc = subprocess.Popen(
            self.spec.command,
            stdin=subprocess.PIPE,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=self.spec.cwd,
            start_new_session=True,
        )
        ident = process_identity(self._proc.pid) or {
            "pid": self._proc.pid,
            "pgid": self._proc.pid,
            "start_ticks": "",
            "cmdline": " ".join(self.spec.command),
        }
        if ident.get("pgid") is None:
            try:
                ident["pgid"] = os.getpgid(self._proc.pid)
            except OSError:
                ident["pgid"] = self._proc.pid
        if self.spec.match_token:
            ident["match_token"] = self.spec.match_token
        if self.spec.port is not None:
            ident["port"] = self.spec.port
        if self.spec.cmdline_markers:
            ident["cmdline_markers"] = list(self.spec.cmdline_markers)
        elif "--serve-role" in self.spec.command:
            markers = ["--serve-role"]
            idx = self.spec.command.index("--serve-role")
            if idx + 1 < len(self.spec.command):
                markers.append(f"--serve-role {self.spec.command[idx + 1]}")
            ident["cmdline_markers"] = markers
            ident["serve_role"] = True
        self._identity = ident
        logger.info(
            "Started %s (pid=%s, pgid=%s)",
            self.spec.name,
            self._proc.pid,
            ident["pgid"],
        )

    def wait_ready(
        self,
        *,
        timeout_s: float = 120.0,
        poll_interval_s: float = 0.25,
    ) -> bool:
        """Poll ``spec.healthcheck_url`` until healthy or child crashes."""
        if not self.spec.healthcheck_url:
            return self.poll() is None
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            exit_code = self.poll()
            if exit_code is not None:
                raise RuntimeError(
                    f"service {self.spec.name!r} exited early with code {exit_code}"
                )
            try:
                url = self.spec.healthcheck_url
                if url.startswith(("unix://", "http+unix://")):
                    sock_path, target_path = split_unix_url(url)
                    if url.startswith("unix://") and not target_path:
                        if (
                            sock_path.endswith("/health")
                            and not Path(sock_path).is_socket()
                        ):
                            sock_path = sock_path[: -len("/health")]
                        target_path = "/health"
                    elif not target_path:
                        target_path = "/health"
                    if Path(sock_path).exists():
                        with httpx.Client(
                            base_url="http://localhost",
                            transport=httpx.HTTPTransport(uds=sock_path),
                            trust_env=False,
                            timeout=2.0,
                        ) as client:
                            resp = client.get(target_path)
                            if 200 <= resp.status_code < 300:
                                return True
                else:
                    with httpx.Client(
                        timeout=2.0, trust_env=not is_same_host_url(url)
                    ) as client:
                        resp = client.get(url)
                        if 200 <= resp.status_code < 300:
                            return True
            except (httpx.HTTPError, OSError, ValueError):
                pass
            time.sleep(poll_interval_s)
        raise TimeoutError(
            f"service {self.spec.name!r} failed readiness check within {timeout_s:.1f}s"
        )

    def stop(self, *, timeout_s: float = 15.0) -> None:
        """Close parent-watch pipe and terminate the entire process group."""
        proc = self._proc
        if proc is not None:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            pid = proc.pid
            pgid = int((self._identity or {}).get("pgid") or pid)
            if proc.poll() is None or list_pgid_pids(pgid):
                _signal_process_group(pgid, pid, signal.SIGTERM)
                deadline = time.monotonic() + max(0.0, timeout_s)
                while time.monotonic() < deadline:
                    leader_done = proc.poll() is not None
                    if leader_done and not list_pgid_pids(pgid):
                        break
                    time.sleep(0.1)
                if proc.poll() is None or list_pgid_pids(pgid):
                    _signal_process_group(pgid, pid, signal.SIGKILL)
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        pass
                    kill_deadline = time.monotonic() + 2.0
                    while list_pgid_pids(pgid) and time.monotonic() < kill_deadline:
                        time.sleep(0.05)
            self._proc = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            except OSError:
                pass
            self._log_file = None
        if self._ipc_dir is not None:
            self._ipc_dir.cleanup()
            self._ipc_dir = None


class ProcessSupervisor:
    """Lifecycle manager for an ordered set of ``SupervisedProcess`` instances."""

    def __init__(self, *, use_short_ipc: bool = True) -> None:
        self._use_short_ipc = use_short_ipc
        self._processes: list[SupervisedProcess] = []

    @property
    def processes(self) -> list[SupervisedProcess]:
        """Return currently registered supervised processes."""
        return list(self._processes)

    def add(self, spec: ProcessSpec) -> SupervisedProcess:
        """Register a process spec with the supervisor."""
        proc = SupervisedProcess(spec, use_short_ipc=self._use_short_ipc)
        self._processes.append(proc)
        return proc

    def start_all(self, *, wait_ready: bool = True, timeout_s: float = 120.0) -> None:
        """Start all registered processes; roll back cleanly on startup failure."""
        started: list[SupervisedProcess] = []
        try:
            for proc in self._processes:
                proc.start()
                started.append(proc)
                if wait_ready:
                    proc.wait_ready(timeout_s=timeout_s)
        except Exception:
            for proc in reversed(started):
                proc.stop()
            raise

    def stop_all(self, *, timeout_s: float = 15.0) -> None:
        """Stop all supervised processes in reverse startup order."""
        for proc in reversed(self._processes):
            proc.stop(timeout_s=timeout_s)

    def __enter__(self) -> ProcessSupervisor:
        return self

    def __exit__(self, *_: object) -> None:
        self.stop_all()
