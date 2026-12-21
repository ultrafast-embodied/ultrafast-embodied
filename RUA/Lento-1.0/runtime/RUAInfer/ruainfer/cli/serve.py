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

"""``ruainfer serve`` CLI entrypoint."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from importlib import import_module
from pathlib import Path

from ruainfer.core.errors import RUAInferError


def add_serve_arguments(
    parser: argparse.ArgumentParser,
) -> argparse.ArgumentParser:
    """Register ``serve`` CLI options on ``parser``."""
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        required=True,
        help="Path to strict v3 YAML config (e.g. configs/lento/b300_1gpu.yaml).",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Override stack name used for runtime state and logs.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Override gateway bind host.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Override gateway bind port.",
    )
    parser.add_argument(
        "--roles",
        type=str,
        default=None,
        help="Comma-separated subset of roles to launch (e.g. planner,grounder).",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=None,
        help="Directory for gateway and endpoint logs.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Readiness timeout in seconds (default: 120.0).",
    )
    parser.add_argument(
        "-d",
        "--detach",
        action="store_true",
        help="Run stack in the background and return once healthy.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved DeploymentPlan JSON and exit without spawning processes.",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Run live plugin preflight checks even when --dry-run is set.",
    )
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser


def build_parser() -> argparse.ArgumentParser:
    """Build parser for ``ruainfer serve``."""
    parser = argparse.ArgumentParser(
        prog="ruainfer serve",
        description="Launch a RUAInfer multi-endpoint inference stack.",
    )
    return add_serve_arguments(parser)


def run_serve(args: argparse.Namespace, raw_argv: Sequence[str] | None = None) -> int:
    """Delegate execution to ``ruainfer.orchestrator.launcher.serve_from_args``."""
    del raw_argv
    try:
        launcher = import_module("ruainfer.orchestrator.launcher")
    except ImportError as exc:
        print(
            f"error: ruainfer.orchestrator.launcher is unavailable: {exc}",
            file=sys.stderr,
        )
        return 1

    try:
        return int(launcher.serve_from_args(args))
    except RUAInferError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``ruainfer serve``."""
    parser = build_parser()
    raw = list(argv) if argv is not None else None
    args = parser.parse_args(raw)
    return run_serve(args, raw)


if __name__ == "__main__":
    sys.exit(main())
