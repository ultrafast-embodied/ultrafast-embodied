#!/usr/bin/env python3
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

"""Decoupled E2E benchmark launcher bridging RUAInfer endpoints to external runners."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any

from ruainfer.client import RUAInferClient
from ruainfer.core.roles import ModelRole


def check_stack_ready(ruainfer_url: str, *, timeout_s: float = 15.0) -> dict[str, Any]:
    """Fetch ``/v1/ruainfer/manifest`` and verify configured role URLs."""
    with RUAInferClient.from_url(ruainfer_url, timeout_s=timeout_s) as sdk:
        manifest = sdk.manifest
        return {
            "stack": manifest.stack,
            "hardware": manifest.hardware,
            "roles": {
                role: ep.to_dict() for role, ep in sorted(manifest.roles.items())
            },
        }


def run_external_e2e(
    ruainfer_url: str,
    runner_cmd: list[str],
    *,
    output_dir: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute an external embodied evaluation command against ``ruainfer_url``."""
    info = check_stack_ready(ruainfer_url)
    env = dict(os.environ)
    env["RUAINFER_URL"] = ruainfer_url
    roles = info["roles"]
    for role in (
        ModelRole.PLANNER.value,
        ModelRole.OBSERVER.value,
        ModelRole.GROUNDER.value,
        ModelRole.SEGMENTER.value,
    ):
        if role in roles:
            env[f"RUAINFER_{role.upper()}_URL"] = str(roles[role]["url"])

    expanded_cmd = [tok.replace("{ruainfer_url}", ruainfer_url) for tok in runner_cmd]
    if dry_run:
        return {
            "status": "dry_run",
            "stack": info,
            "command": expanded_cmd,
        }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    proc = subprocess.run(expanded_cmd, env=env, check=False)
    elapsed_s = round(time.monotonic() - t0, 3)
    result = {
        "status": "ok" if proc.returncode == 0 else "failed",
        "returncode": proc.returncode,
        "elapsed_s": elapsed_s,
        "command": expanded_cmd,
        "stack": info,
    }
    if output_dir is not None:
        (output_dir / "e2e_run_summary.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
    return result


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for decoupled E2E suite execution."""
    ap = argparse.ArgumentParser(
        description="Run external embodied E2E evaluation against a RUAInfer stack."
    )
    ap.add_argument("--ruainfer-url", required=True)
    ap.add_argument(
        "--runner-cmd",
        required=True,
        help="Quoted external runner command (may use {ruainfer_url} placeholder).",
    )
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    cmd = shlex.split(args.runner_cmd)
    if not cmd:
        ap.error("--runner-cmd cannot be empty")
    res = run_external_e2e(
        args.ruainfer_url,
        cmd,
        output_dir=args.output_dir,
        dry_run=args.dry_run,
    )
    print(json.dumps(res, indent=2))
    return 0 if res.get("returncode", 0) == 0 else int(res["returncode"])


if __name__ == "__main__":
    raise SystemExit(main())
