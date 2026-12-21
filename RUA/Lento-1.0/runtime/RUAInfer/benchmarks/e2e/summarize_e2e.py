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

"""Read-only summary formatter for archived E2E JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

DEFAULT_E2E_DIR = Path(__file__).resolve().parents[1] / "results" / "e2e"


def summarize_e2e_dir(e2e_dir: Path) -> list[dict[str, Any]]:
    """Collect structured E2E metrics from archived JSON files."""
    records: list[dict[str, Any]] = []
    if not e2e_dir.is_dir():
        return records
    for path in sorted(e2e_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        for run_name, body in payload.items():
            if not isinstance(body, dict):
                continue
            records.append(
                {
                    "file": path.name,
                    "run": run_name,
                    "total": body.get("overall_total"),
                    "sr_600_percent": body.get("overall_sr_600_percent"),
                    "sr_1000_percent": body.get("overall_sr_1000_percent"),
                    "sr_2000_percent": body.get("overall_sr_2000_percent"),
                }
            )
    return records


def main(argv: list[str] | None = None) -> int:
    """Print archived E2E benchmark summary JSON."""
    ap = argparse.ArgumentParser(description="Summarize archived E2E results.")
    ap.add_argument("--e2e-dir", type=Path, default=DEFAULT_E2E_DIR)
    args = ap.parse_args(argv)
    print(json.dumps(summarize_e2e_dir(args.e2e_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
