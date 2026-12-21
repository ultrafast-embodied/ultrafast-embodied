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

"""Unified ``ruainfer`` CLI entrypoint."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from ruainfer import __version__
from ruainfer.cli.doctor import add_doctor_arguments, run_doctor
from ruainfer.cli.serve import add_serve_arguments, run_serve
from ruainfer.cli.status import add_status_arguments, run_status
from ruainfer.cli.stop import add_stop_arguments, run_stop


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``ruainfer`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="ruainfer",
        description="RUAInfer: standalone embodied inference serving and client CLI.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"ruainfer {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="<command>")

    serve_parser = subparsers.add_parser(
        "serve",
        help="Launch a RUAInfer stack.",
    )
    add_serve_arguments(serve_parser)

    stop_parser = subparsers.add_parser(
        "stop",
        help="Stop a running RUAInfer stack and clean up process groups.",
    )
    add_stop_arguments(stop_parser)

    status_parser = subparsers.add_parser(
        "status",
        help="Inspect persisted RUAInfer stacks and endpoint health.",
    )
    add_status_arguments(status_parser)

    doctor_parser = subparsers.add_parser(
        "doctor",
        help="Inspect GPU, MPS, SHM, and dependency readiness.",
    )
    add_doctor_arguments(doctor_parser)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the ``ruainfer`` CLI."""
    parser = build_parser()
    raw = list(argv) if argv is not None else None
    args = parser.parse_args(raw)

    if args.command == "serve":
        sub_argv = raw[1:] if raw is not None else sys.argv[2:]
        return run_serve(args, sub_argv)
    if args.command == "stop":
        return run_stop(args)
    if args.command == "status":
        return run_status(args)
    if args.command == "doctor":
        return run_doctor(args)

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
