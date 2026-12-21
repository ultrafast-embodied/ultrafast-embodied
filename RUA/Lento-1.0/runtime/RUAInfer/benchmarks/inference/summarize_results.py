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

"""Read-only summary script for archived JSONs in ``benchmarks/results/``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def collect_inference_summaries(results_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Scan archived JSON files under ``results_dir/{a800,h100,b300}``."""
    summary: dict[str, list[dict[str, Any]]] = {}
    for hw in ("a800", "h100", "b300"):
        hw_dir = results_dir / hw
        items: list[dict[str, Any]] = []
        if hw_dir.is_dir():
            for path in sorted(hw_dir.glob("*.json")):
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                items.append(
                    {
                        "file": path.name,
                        "keys": sorted(data.keys()) if isinstance(data, dict) else [],
                    }
                )
        summary[hw] = items
    return summary


def main(argv: list[str] | None = None) -> int:
    """Print archived inference benchmark file index."""
    ap = argparse.ArgumentParser(description="Summarize archived inference JSONs.")
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = ap.parse_args(argv)
    print(json.dumps(collect_inference_summaries(args.results_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
