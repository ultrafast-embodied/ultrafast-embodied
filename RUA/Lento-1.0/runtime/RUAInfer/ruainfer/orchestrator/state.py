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

"""Atomic runtime state persistence for managed RUAInfer stacks."""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def get_state_dir(state_dir: str | Path | None = None) -> Path:
    """Return the directory holding stack runtime state files."""
    if state_dir is not None:
        return Path(state_dir)
    override = os.environ.get("RUAINFER_STATE_DIR")
    if override:
        return Path(override)
    return Path.home() / ".cache" / "ruainfer" / "stacks"


def get_log_dir(name: str, log_dir: str | Path | None = None) -> Path:
    """Return the log directory for stack ``name``."""
    if log_dir is not None:
        return Path(log_dir)
    safe = _validate_stack_name(name)
    return Path.home() / ".cache" / "ruainfer" / "logs" / safe


def _validate_stack_name(name: str) -> str:
    clean = str(name).strip()
    if not clean or clean in {".", ".."} or not _SAFE_NAME_RE.fullmatch(clean):
        raise ValueError(f"invalid stack name {name!r}")
    return clean


def stack_state_path(
    name: str,
    *,
    state_dir: str | Path | None = None,
) -> Path:
    """Return ``<state_dir>/<name>.json`` for stack ``name``."""
    safe = _validate_stack_name(name)
    return get_state_dir(state_dir) / f"{safe}.json"


@dataclass
class EndpointProcessState:
    """Persisted process-group identity and endpoint metadata for a managed service."""

    name: str
    pid: int
    pgid: int
    start_ticks: str
    cmdline_markers: list[str] = field(default_factory=list)
    port: int | None = None
    url: str | None = None
    healthcheck_url: str | None = None
    log_path: str | None = None
    match_token: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize endpoint state to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "pid": int(self.pid),
            "pgid": int(self.pgid),
            "start_ticks": str(self.start_ticks),
            "cmdline_markers": [str(m) for m in self.cmdline_markers],
            "port": int(self.port) if self.port is not None else None,
            "url": self.url,
            "healthcheck_url": self.healthcheck_url,
            "log_path": self.log_path,
            "match_token": self.match_token,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EndpointProcessState:
        """Deserialize endpoint state from a dictionary."""
        port_val = data.get("port")
        return cls(
            name=str(data["name"]),
            pid=int(data["pid"]),
            pgid=int(data.get("pgid", data["pid"])),
            start_ticks=str(data.get("start_ticks", "")),
            cmdline_markers=[str(m) for m in data.get("cmdline_markers", ()) if m],
            port=int(port_val) if port_val is not None else None,
            url=str(data["url"]) if data.get("url") is not None else None,
            healthcheck_url=(
                str(data["healthcheck_url"])
                if data.get("healthcheck_url") is not None
                else None
            ),
            log_path=(
                str(data["log_path"]) if data.get("log_path") is not None else None
            ),
            match_token=(
                str(data["match_token"])
                if data.get("match_token") is not None
                else None
            ),
        )


@dataclass
class StackRuntimeState:
    """Persisted runtime metadata for a launched RUAInfer stack."""

    name: str
    gateway_url: str
    gateway_pid: int | None = None
    gateway_pgid: int | None = None
    gateway_start_ticks: str | None = None
    gateway_cmdline_markers: list[str] = field(default_factory=list)
    endpoints: list[EndpointProcessState] = field(default_factory=list)
    log_dir: str | None = None
    mps: dict[str, Any] | None = None
    shm: dict[str, Any] | None = None
    config_path: str | None = None
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        """Serialize stack runtime state to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "gateway_url": self.gateway_url,
            "gateway_pid": (
                int(self.gateway_pid) if self.gateway_pid is not None else None
            ),
            "gateway_pgid": (
                int(self.gateway_pgid) if self.gateway_pgid is not None else None
            ),
            "gateway_start_ticks": self.gateway_start_ticks,
            "gateway_cmdline_markers": [str(m) for m in self.gateway_cmdline_markers],
            "endpoints": [ep.to_dict() for ep in self.endpoints],
            "log_dir": self.log_dir,
            "mps": dict(self.mps) if self.mps is not None else None,
            "shm": dict(self.shm) if self.shm is not None else None,
            "config_path": self.config_path,
            "created_at": float(self.created_at),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StackRuntimeState:
        """Deserialize stack runtime state from a dictionary."""
        gw_pid = data.get("gateway_pid")
        gw_pgid = data.get("gateway_pgid")
        return cls(
            name=str(data["name"]),
            gateway_url=str(data["gateway_url"]),
            gateway_pid=int(gw_pid) if gw_pid is not None else None,
            gateway_pgid=int(gw_pgid) if gw_pgid is not None else None,
            gateway_start_ticks=(
                str(data["gateway_start_ticks"])
                if data.get("gateway_start_ticks") is not None
                else None
            ),
            gateway_cmdline_markers=[
                str(m) for m in data.get("gateway_cmdline_markers", ()) if m
            ],
            endpoints=[
                EndpointProcessState.from_dict(ep) for ep in data.get("endpoints", ())
            ],
            log_dir=str(data["log_dir"]) if data.get("log_dir") is not None else None,
            mps=dict(data["mps"]) if isinstance(data.get("mps"), Mapping) else None,
            shm=dict(data["shm"]) if isinstance(data.get("shm"), Mapping) else None,
            config_path=(
                str(data["config_path"])
                if data.get("config_path") is not None
                else None
            ),
            created_at=float(data.get("created_at", 0.0)),
        )

    def process_entries(self, *, include_gateway: bool = False) -> list[dict[str, Any]]:
        """Return process ownership entries ordered for ``stop_owned_processes``."""
        entries: list[dict[str, Any]] = []
        if (
            include_gateway
            and self.gateway_pid is not None
            and self.gateway_pgid is not None
            and self.gateway_start_ticks
        ):
            entries.append(
                {
                    "name": "gateway",
                    "pid": int(self.gateway_pid),
                    "pgid": int(self.gateway_pgid),
                    "start_ticks": self.gateway_start_ticks,
                    "cmdline_markers": list(self.gateway_cmdline_markers),
                }
            )
        for ep in self.endpoints:
            entries.append(ep.to_dict())
        return entries


def write_stack_state(
    state: StackRuntimeState | Mapping[str, Any],
    *,
    state_dir: str | Path | None = None,
    path: str | Path | None = None,
) -> Path:
    """Atomically persist stack runtime state to ``~/.cache/ruainfer/stacks/<name>.json``."""
    payload = (
        state.to_dict()
        if isinstance(state, StackRuntimeState)
        else StackRuntimeState.from_dict(state).to_dict()
    )
    target = (
        Path(path)
        if path is not None
        else stack_state_path(str(payload["name"]), state_dir=state_dir)
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(target.parent),
            prefix=f".{target.stem}-",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(payload, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return target


def load_stack_state(
    name: str,
    *,
    state_dir: str | Path | None = None,
    path: str | Path | None = None,
) -> StackRuntimeState | None:
    """Load persisted runtime state for stack ``name``, or ``None`` if absent."""
    target = (
        Path(path) if path is not None else stack_state_path(name, state_dir=state_dir)
    )
    if not target.is_file():
        return None
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError(f"stack state file {target} does not contain a JSON object")
    return StackRuntimeState.from_dict(data)


def list_stack_states(
    *,
    state_dir: str | Path | None = None,
) -> list[StackRuntimeState]:
    """Return all persisted ``StackRuntimeState`` records sorted by stack name."""
    root = get_state_dir(state_dir)
    if not root.is_dir():
        return []
    states: list[StackRuntimeState] = []
    for item in sorted(root.glob("*.json")):
        try:
            data = json.loads(item.read_text(encoding="utf-8"))
            if isinstance(data, Mapping):
                states.append(StackRuntimeState.from_dict(data))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sorted(states, key=lambda st: st.name)


def remove_stack_state(
    name: str,
    *,
    state_dir: str | Path | None = None,
    path: str | Path | None = None,
) -> bool:
    """Remove persisted runtime state file for stack ``name`` if present."""
    target = (
        Path(path) if path is not None else stack_state_path(name, state_dir=state_dir)
    )
    try:
        target.unlink()
        return True
    except FileNotFoundError:
        return False
