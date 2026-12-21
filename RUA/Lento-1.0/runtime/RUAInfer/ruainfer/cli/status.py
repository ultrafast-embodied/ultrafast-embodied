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

"""``ruainfer status`` CLI entrypoint."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx

from ruainfer.orchestrator.state import (
    StackRuntimeState,
    list_stack_states,
    load_stack_state,
)
from ruainfer.orchestrator.supervisor import (
    is_owned_process,
    list_pgid_pids,
    process_identity,
)


def add_status_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register ``status`` CLI options on ``parser``."""
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Persisted stack name to inspect.",
    )
    parser.add_argument(
        "--gateway",
        type=str,
        default=None,
        help="Gateway URL to query directly.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        dest="show_all",
        help="Show all persisted stacks.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit status as JSON.",
    )
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser


def build_parser() -> argparse.ArgumentParser:
    """Build parser for ``ruainfer status``."""
    parser = argparse.ArgumentParser(
        prog="ruainfer status",
        description="Inspect persisted RUAInfer stacks, process groups, and health.",
    )
    return add_status_arguments(parser)


def _probe_http_json(url: str, *, timeout_s: float = 2.0) -> tuple[bool, Any]:
    try:
        with httpx.Client(timeout=timeout_s, trust_env=False) as client:
            resp = client.get(url)
            if 200 <= resp.status_code < 300:
                try:
                    return True, resp.json()
                except Exception:
                    return True, {"status_code": resp.status_code}
            return False, {"status_code": resp.status_code}
    except Exception as exc:
        return False, {"error": str(exc)}


def inspect_stack_state(
    state: StackRuntimeState,
    *,
    timeout_s: float = 2.0,
) -> dict[str, Any]:
    """Inspect live ``/proc`` ownership and ``/health`` for a persisted stack."""
    gw_ok, gw_health = _probe_http_json(
        f"{state.gateway_url.rstrip('/')}/health", timeout_s=timeout_s
    )
    endpoints_status: list[dict[str, Any]] = []
    for ep in state.endpoints:
        entry = ep.to_dict()
        owned = is_owned_process(entry)
        ident = process_identity(ep.pid)
        pgid_pids = list_pgid_pids(ep.pgid)
        ep_healthy: bool | None = None
        if ep.healthcheck_url:
            ep_healthy, _ = _probe_http_json(ep.healthcheck_url, timeout_s=timeout_s)
        endpoints_status.append(
            {
                "name": ep.name,
                "pid": ep.pid,
                "pgid": ep.pgid,
                "owned": owned,
                "alive": bool(ident is not None and owned) or bool(pgid_pids),
                "pgid_live_pids": pgid_pids,
                "port": ep.port,
                "url": ep.url,
                "healthy": ep_healthy,
                "log_path": ep.log_path,
            }
        )

    return {
        "name": state.name,
        "gateway_url": state.gateway_url,
        "gateway_healthy": gw_ok,
        "gateway_health": gw_health,
        "gateway_pid": state.gateway_pid,
        "gateway_pgid": state.gateway_pgid,
        "log_dir": state.log_dir,
        "mps": state.mps,
        "shm": state.shm,
        "endpoints": endpoints_status,
    }


def _print_human_report(report: dict[str, Any]) -> None:
    stacks = report.get("stacks", [])
    if not stacks:
        print("No active or persisted RUAInfer stacks found.")
        return
    for st in stacks:
        gw_state = "healthy" if st.get("gateway_healthy") else "unreachable"
        print(f"Stack {st['name']!r}: gateway={st['gateway_url']} ({gw_state})")
        if st.get("log_dir"):
            print(f"  log_dir: {st['log_dir']}")
        for ep in st.get("endpoints", []):
            proc_state = "alive" if ep.get("alive") else "dead"
            health_str = (
                f", health={'ok' if ep['healthy'] else 'fail'}"
                if ep.get("healthy") is not None
                else ""
            )
            print(
                f"  - {ep['name']}: pid={ep['pid']} pgid={ep['pgid']} "
                f"({proc_state}{health_str}) url={ep.get('url') or '-'}"
            )


def run_status(args: argparse.Namespace) -> int:
    """Execute ``ruainfer status``."""
    state_dir = getattr(args, "state_dir", None)
    name = getattr(args, "name", None)
    gateway = getattr(args, "gateway", None)
    as_json = bool(getattr(args, "as_json", False))

    stacks_report: list[dict[str, Any]] = []
    if name:
        st = load_stack_state(name, state_dir=state_dir)
        if st is None:
            if as_json:
                print(
                    json.dumps(
                        {"stacks": [], "error": f"stack {name!r} not found"}, indent=2
                    )
                )
            else:
                print(
                    f"error: no persisted state found for stack {name!r}",
                    file=sys.stderr,
                )
            return 1
        stacks_report.append(inspect_stack_state(st))
    elif gateway:
        norm_gw = gateway.rstrip("/")
        matched = [
            st
            for st in list_stack_states(state_dir=state_dir)
            if st.gateway_url.rstrip("/") == norm_gw
        ]
        if matched:
            stacks_report.extend(inspect_stack_state(st) for st in matched)
        else:
            gw_ok, gw_health = _probe_http_json(f"{norm_gw}/health")
            mf_ok, manifest = _probe_http_json(f"{norm_gw}/v1/ruainfer/manifest")
            stack_name = (
                manifest.get("stack", "unknown")
                if mf_ok and isinstance(manifest, dict)
                else "unknown"
            )
            stacks_report.append(
                {
                    "name": stack_name,
                    "gateway_url": gateway,
                    "gateway_healthy": gw_ok,
                    "gateway_health": gw_health,
                    "manifest": manifest if mf_ok else None,
                    "endpoints": [],
                }
            )
    else:
        for st in list_stack_states(state_dir=state_dir):
            stacks_report.append(inspect_stack_state(st))

    report = {"stacks": stacks_report}
    if as_json:
        print(json.dumps(report, indent=2))
    else:
        _print_human_report(report)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``ruainfer status``."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return run_status(args)


if __name__ == "__main__":
    sys.exit(main())
