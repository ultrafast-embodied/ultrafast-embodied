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

"""``ruainfer stop`` CLI entrypoint."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx

from ruainfer.config.schema import MpsConfig
from ruainfer.orchestrator.mps import CudaMpsManager
from ruainfer.orchestrator.state import (
    StackRuntimeState,
    list_stack_states,
    load_stack_state,
    remove_stack_state,
)
from ruainfer.orchestrator.supervisor import (
    is_owned_process,
    list_pgid_pids,
    stop_owned_processes,
)


def add_stop_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register ``stop`` CLI options on ``parser``."""
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Persisted stack name to stop.",
    )
    parser.add_argument(
        "--gateway",
        type=str,
        default=None,
        help="Gateway URL to shut down via POST /v1/admin/shutdown.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        dest="stop_all",
        help="Stop all persisted stacks.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="Seconds to wait after SIGTERM before SIGKILL (default: 15.0).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Send SIGKILL immediately without waiting for graceful exit.",
    )
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser


def build_parser() -> argparse.ArgumentParser:
    """Build parser for ``ruainfer stop``."""
    parser = argparse.ArgumentParser(
        prog="ruainfer stop",
        description="Stop a running RUAInfer stack and clean up its process groups.",
    )
    return add_stop_arguments(parser)


def _request_gateway_shutdown(
    gateway_url: str, *, timeout_s: float = 5.0
) -> tuple[bool, str | None]:
    url = f"{gateway_url.rstrip('/')}/v1/admin/shutdown"
    try:
        with httpx.Client(timeout=timeout_s, trust_env=False) as client:
            resp = client.post(url, json={})
            if 200 <= resp.status_code < 300:
                return True, None
            return False, f"HTTP {resp.status_code}"
    except Exception as exc:
        return False, str(exc)


def _cleanup_shm_metadata(shm_meta: dict[str, Any] | None) -> list[str]:
    if not shm_meta:
        return []
    cleaned: list[str] = []
    allowed_root = Path("/dev/shm/ruainfer").resolve()
    for key in ("files", "paths", "arenas"):
        items = shm_meta.get(key)
        if not isinstance(items, list):
            continue
        for raw_item in items:
            try:
                candidate = Path(str(raw_item)).resolve()
            except OSError:
                continue
            if candidate == allowed_root or not candidate.is_relative_to(allowed_root):
                continue
            if candidate.is_dir():
                shutil.rmtree(candidate, ignore_errors=True)
                cleaned.append(str(candidate))
            elif candidate.exists():
                try:
                    candidate.unlink()
                    cleaned.append(str(candidate))
                except OSError:
                    pass
    return cleaned


def stop_stack_state(
    state: StackRuntimeState,
    *,
    timeout_s: float = 15.0,
    force: bool = False,
    state_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Stop one persisted stack via admin HTTP shutdown and/or ``os.killpg``."""
    http_ok = False
    http_error: str | None = None
    if not force and state.gateway_url:
        http_ok, http_error = _request_gateway_shutdown(
            state.gateway_url,
            timeout_s=min(max(timeout_s, 1.0), 5.0),
        )
        if http_ok:
            wait_deadline = time.monotonic() + min(max(timeout_s, 0.0), 3.0)
            while time.monotonic() < wait_deadline:
                entries_now = state.process_entries(include_gateway=False)
                if not any(
                    is_owned_process(e) or bool(list_pgid_pids(int(e["pgid"])))
                    for e in entries_now
                ):
                    break
                time.sleep(0.1)

    entries = state.process_entries(include_gateway=False)
    try:
        self_pgid = os.getpgrp()
    except OSError:
        self_pgid = -1
    if (
        state.gateway_pid is not None
        and state.gateway_pgid is not None
        and state.gateway_start_ticks
        and int(state.gateway_pid) != os.getpid()
        and int(state.gateway_pgid) != self_pgid
    ):
        entries.insert(
            0,
            {
                "name": "gateway",
                "pid": int(state.gateway_pid),
                "pgid": int(state.gateway_pgid),
                "start_ticks": state.gateway_start_ticks,
                "cmdline_markers": list(state.gateway_cmdline_markers),
            },
        )

    kill_report = stop_owned_processes(
        entries,
        timeout_s=0.0 if force else timeout_s,
        force=force,
    )

    mps_stopped = False
    if state.mps and state.mps.get("enabled"):
        mps_cfg = MpsConfig(
            enabled=True,
            pipe_directory=str(
                state.mps.get("pipe_directory", "/tmp/ruainfer-mps-pipe")
            ),
            log_directory=str(state.mps.get("log_directory", "/tmp/ruainfer-mps-log")),
        )
        CudaMpsManager(
            mps_cfg,
            cuda_visible_devices=str(state.mps.get("cuda_visible_devices", "0")),
        ).stop()
        mps_stopped = True

    shm_cleaned = _cleanup_shm_metadata(state.shm)
    state_removed = remove_stack_state(state.name, state_dir=state_dir)
    return {
        "name": state.name,
        "gateway_url": state.gateway_url,
        "http_shutdown_ok": http_ok,
        "http_shutdown_error": http_error,
        "kill_report": kill_report,
        "mps_stopped": mps_stopped,
        "shm_cleaned": shm_cleaned,
        "state_removed": state_removed,
    }


def run_stop(args: argparse.Namespace) -> int:
    """Execute ``ruainfer stop``."""
    state_dir = getattr(args, "state_dir", None)
    name = getattr(args, "name", None)
    gateway = getattr(args, "gateway", None)
    stop_all = bool(getattr(args, "stop_all", False))
    timeout_s = float(getattr(args, "timeout", 15.0))
    force = bool(getattr(args, "force", False))

    if not any((name, gateway, stop_all)):
        print(
            "error: specify --name <stack>, --gateway <url>, or --all",
            file=sys.stderr,
        )
        return 2

    targets: list[StackRuntimeState] = []
    if stop_all:
        targets = list_stack_states(state_dir=state_dir)
        if not targets:
            print("No persisted stacks found.")
            return 0
    elif name:
        st = load_stack_state(name, state_dir=state_dir)
        if st is None:
            print(
                f"error: no persisted state found for stack {name!r}", file=sys.stderr
            )
            return 1
        targets = [st]
    elif gateway:
        norm_gw = gateway.rstrip("/")
        for st in list_stack_states(state_dir=state_dir):
            if st.gateway_url.rstrip("/") == norm_gw:
                targets.append(st)
        if not targets:
            ok, err = _request_gateway_shutdown(
                gateway, timeout_s=min(max(timeout_s, 1.0), 5.0)
            )
            if not ok:
                print(
                    f"error: failed to shut down gateway {gateway}: {err}",
                    file=sys.stderr,
                )
                return 1
            print(
                json.dumps({"gateway_url": gateway, "http_shutdown_ok": True}, indent=2)
            )
            return 0

    results = [
        stop_stack_state(
            st,
            timeout_s=timeout_s,
            force=force,
            state_dir=state_dir,
        )
        for st in targets
    ]
    print(json.dumps({"stopped": results}, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``ruainfer stop``."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return run_stop(args)


if __name__ == "__main__":
    sys.exit(main())
