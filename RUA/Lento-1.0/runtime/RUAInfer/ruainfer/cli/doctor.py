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

"""``ruainfer doctor`` diagnostic CLI."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
from collections.abc import Sequence
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from ruainfer.config import load_config
from ruainfer.config.plan import resolve_endpoint_plugins
from ruainfer.core.errors import RUAInferError
from ruainfer.plugins import RuntimeProbe
from ruainfer.utils.rpc.codec import is_shm_available

_CORE_MODULES = ("httpx", "msgpack", "numpy", "yaml", "pydantic")
_OPTIONAL_MODULES = ("torch", "vllm", "sglang", "PIL")


def add_doctor_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register ``doctor`` CLI options on ``parser``."""
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit diagnostics as JSON.",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=None,
        help="Validate a strict v3 YAML config and run plugin preflight checks.",
    )
    return parser


def build_parser() -> argparse.ArgumentParser:
    """Build parser for ``ruainfer doctor``."""
    parser = argparse.ArgumentParser(
        prog="ruainfer doctor",
        description="Inspect host GPU, SHM, MPS, dependencies, and config preflights.",
    )
    return add_doctor_arguments(parser)


def _detect_gpus() -> list[dict[str, Any]]:
    """Detect NVIDIA GPUs lazily via nvidia-smi or torch.cuda."""
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            proc = subprocess.run(
                [
                    smi,
                    "--query-gpu=index,name,memory.total,compute_cap",
                    "--format=csv,noheader,nounits",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=3.0,
            )
            gpus: list[dict[str, Any]] = []
            for line in proc.stdout.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 4:
                    continue
                try:
                    gpus.append(
                        {
                            "index": int(parts[0]),
                            "name": parts[1],
                            "memory_total_mb": int(float(parts[2])),
                            "compute_capability": parts[3],
                        }
                    )
                except ValueError:
                    continue
            if gpus:
                return gpus
        except Exception:
            pass

    if find_spec("torch") is not None:
        try:
            import torch

            if torch.cuda.is_available():
                result: list[dict[str, Any]] = []
                for idx in range(torch.cuda.device_count()):
                    props = torch.cuda.get_device_properties(idx)
                    cap = torch.cuda.get_device_capability(idx)
                    result.append(
                        {
                            "index": idx,
                            "name": str(props.name),
                            "memory_total_mb": int(props.total_memory // (1024 * 1024)),
                            "compute_capability": f"{cap[0]}.{cap[1]}",
                        }
                    )
                return result
        except Exception:
            pass
    return []


def collect_diagnostics(
    *,
    config_path: str | Path | None = None,
    probe: RuntimeProbe | None = None,
) -> dict[str, Any]:
    """Collect host environment, dependency, and optional config preflight checks."""
    core_status = {mod: find_spec(mod) is not None for mod in _CORE_MODULES}
    optional_status = {mod: find_spec(mod) is not None for mod in _OPTIONAL_MODULES}
    gpus = _detect_gpus()

    config_info: dict[str, Any] | None = None
    config_error: str | None = None
    plugin_preflights: list[dict[str, Any]] = []

    if config_path is not None:
        try:
            cfg = load_config(config_path)
            resolved_plugins = resolve_endpoint_plugins(cfg)
            active_probe = probe or RuntimeProbe()
            for ep_name, ep_cfg in cfg.endpoints.items():
                for plugin, plugin_cfg in resolved_plugins[ep_name]:
                    try:
                        plugin.preflight_check(ep_cfg, plugin_cfg, probe=active_probe)
                        plugin_preflights.append(
                            {
                                "endpoint": ep_name,
                                "plugin": plugin.name,
                                "passed": True,
                                "error": None,
                            }
                        )
                    except RUAInferError as exc:
                        plugin_preflights.append(
                            {
                                "endpoint": ep_name,
                                "plugin": plugin.name,
                                "passed": False,
                                "error": str(exc),
                            }
                        )
            config_info = {
                "path": str(config_path),
                "name": cfg.name,
                "endpoints": sorted(cfg.endpoints),
                "roles": sorted(cfg.roles),
            }
        except RUAInferError as exc:
            config_error = str(exc)

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "shm_available": is_shm_available(),
        "mps_available": shutil.which("nvidia-cuda-mps-control") is not None,
        "torch_cuda_available": bool(gpus),
        "gpus": gpus,
        "core_dependencies": core_status,
        "optional_dependencies": optional_status,
        "config": config_info,
        "config_error": config_error,
        "plugin_preflights": plugin_preflights,
    }


def run_doctor(args: argparse.Namespace) -> int:
    """Execute host diagnostics and print a report."""
    report = collect_diagnostics(config_path=getattr(args, "config", None))
    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Python: {report['python']} ({report['platform']})")
        print(f"SHM (/dev/shm): {'ok' if report['shm_available'] else 'unavailable'}")
        print(f"CUDA MPS binary: {'ok' if report['mps_available'] else 'missing'}")
        if report["gpus"]:
            for gpu in report["gpus"]:
                print(
                    f"  GPU {gpu['index']}: {gpu['name']} "
                    f"({gpu['memory_total_mb']} MiB, sm={gpu['compute_capability']})"
                )
        else:
            print("  GPUs: none detected (CPU-only client mode supported)")
        print(
            "Core deps: "
            + ", ".join(
                f"{k}={'ok' if v else 'missing'}"
                for k, v in report["core_dependencies"].items()
            )
        )
        print(
            "Optional GPU deps: "
            + ", ".join(
                f"{k}={'ok' if v else 'missing'}"
                for k, v in report["optional_dependencies"].items()
            )
        )
        if report["config"] is not None:
            print(
                f"Config: {report['config']['path']} "
                f"(stack={report['config']['name']}, "
                f"endpoints={len(report['config']['endpoints'])}, "
                f"roles={len(report['config']['roles'])})"
            )
        if report["config_error"]:
            print(f"Config error: {report['config_error']}")
        for pf in report["plugin_preflights"]:
            status = "ok" if pf["passed"] else f"failed ({pf['error']})"
            print(f"  Plugin [{pf['endpoint']}:{pf['plugin']}]: {status}")

    missing_core = [k for k, ok in report["core_dependencies"].items() if not ok]
    failed_preflights = [p for p in report["plugin_preflights"] if not p["passed"]]
    return 1 if missing_core or report["config_error"] or failed_preflights else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``ruainfer doctor``."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return run_doctor(args)


if __name__ == "__main__":
    sys.exit(main())
