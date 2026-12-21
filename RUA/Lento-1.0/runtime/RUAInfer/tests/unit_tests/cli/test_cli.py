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

"""Unit tests for ``ruainfer.cli`` entrypoints."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from ruainfer.cli import doctor, serve, status, stop
from ruainfer.cli import main as cli_main
from ruainfer.core.manifest import RoleEndpoint, StackManifest
from ruainfer.orchestrator.launcher import ManifestHttpServer
from ruainfer.orchestrator.state import (
    EndpointProcessState,
    StackRuntimeState,
    load_stack_state,
    write_stack_state,
)
from ruainfer.orchestrator.supervisor import process_identity

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_cli_version_and_subcommands(capsys: pytest.CaptureFixture[str]) -> None:
    parser = cli_main.build_parser()
    subparsers_action = next(
        a for a in parser._actions if getattr(a, "choices", None) is not None
    )
    assert set(subparsers_action.choices) == {"serve", "stop", "status", "doctor"}

    with pytest.raises(SystemExit) as exc_info:
        cli_main.main(["--version"])
    assert exc_info.value.code == 0
    assert "ruainfer 0.1.0" in capsys.readouterr().out


def test_cli_doctor_json_and_config_preflight(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = doctor.main(["--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["config"] is None
    assert all(payload["core_dependencies"].values())

    # On CPU-only CI without B300/vllm, doctor --config surfaces plugin preflight failure
    preset = REPO_ROOT / "configs" / "lento" / "b300_1gpu.yaml"
    rc_cfg = doctor.main(["--json", "--config", str(preset)])
    cfg_payload = json.loads(capsys.readouterr().out)
    assert cfg_payload["config"]["name"] == "lento"
    assert cfg_payload["config_error"] is None
    assert len(cfg_payload["plugin_preflights"]) == 2
    assert rc_cfg in (0, 1)


def test_cli_serve_requires_config_and_delegates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        serve.main(["--dry-run"])
    assert exc_info.value.code == 2

    cfg_path = REPO_ROOT / "configs" / "lento" / "a800_8gpu.yaml"
    called: dict[str, object] = {}
    fake_launcher = SimpleNamespace(
        serve_from_args=lambda args: (
            called.update(
                {
                    "config": args.config,
                    "name": args.name,
                    "host": args.host,
                    "port": args.port,
                    "log_dir": args.log_dir,
                    "timeout": args.timeout,
                    "detach": args.detach,
                    "dry_run": args.dry_run,
                }
            )
            or 0
        )
    )
    monkeypatch.setitem(sys.modules, "ruainfer.orchestrator.launcher", fake_launcher)
    rc = serve.main(
        [
            "-c",
            str(cfg_path),
            "--name",
            "demo",
            "--host",
            "127.0.0.1",
            "--port",
            "18080",
            "--log-dir",
            str(tmp_path / "logs"),
            "--timeout",
            "45.0",
            "-d",
            "--dry-run",
        ]
    )
    assert rc == 0
    assert called == {
        "config": cfg_path,
        "name": "demo",
        "host": "127.0.0.1",
        "port": 18080,
        "log_dir": tmp_path / "logs",
        "timeout": 45.0,
        "detach": True,
        "dry_run": True,
    }


def test_cli_serve_dry_run_end_to_end(capsys: pytest.CaptureFixture[str]) -> None:
    cfg_path = REPO_ROOT / "configs" / "lento" / "b300_1gpu.yaml"
    rc = cli_main.main(["serve", "-c", str(cfg_path), "--dry-run"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["stack_name"] == "lento"
    assert set(plan["endpoints"]) == {"qwen27b", "molmo", "fastseg"}
    assert plan["endpoints"]["qwen27b"]["applied_plugins"] == ["blackwell_megakernel"]


def test_cli_status_and_stop_lifecycle(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    state_dir = tmp_path / "stacks"
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=True,
    )
    try:
        ident = process_identity(proc.pid)
        assert ident is not None

        shutdown_calls: list[dict[str, object]] = []
        manifest = StackManifest(
            stack="test-stack",
            hardware="v3",
            roles={
                "planner": RoleEndpoint(
                    url="http://127.0.0.1:26793/v1",
                    protocol="openai_http",
                    model_id="qwen",
                )
            },
        )
        with ManifestHttpServer(
            manifest,
            port=0,
            on_shutdown=lambda req: (
                shutdown_calls.append(req) or {"acknowledged": True}
            ),
            auto_stop_on_shutdown=False,
        ) as srv:
            state = StackRuntimeState(
                name="test-stack",
                gateway_url=srv.url,
                endpoints=[
                    EndpointProcessState(
                        name="planner",
                        pid=proc.pid,
                        pgid=int(ident["pgid"]),
                        start_ticks=str(ident["start_ticks"]),
                        cmdline_markers=["time.sleep(60)"],
                        port=26793,
                    )
                ],
                log_dir=str(tmp_path / "logs"),
                mps={"enabled": False},
            )
            write_stack_state(state, state_dir=state_dir)

            rc = status.main(
                ["--name", "test-stack", "--json", "--state-dir", str(state_dir)]
            )
            assert rc == 0
            st_payload = json.loads(capsys.readouterr().out)
            assert len(st_payload["stacks"]) == 1
            stack_entry = st_payload["stacks"][0]
            assert stack_entry["gateway_healthy"] is True
            assert stack_entry["endpoints"][0]["alive"] is True
            assert stack_entry["endpoints"][0]["owned"] is True

            rc = status.main(
                ["--gateway", srv.url, "--json", "--state-dir", str(state_dir)]
            )
            assert rc == 0
            gw_payload = json.loads(capsys.readouterr().out)
            assert gw_payload["stacks"][0]["gateway_healthy"] is True

            rc = stop.main(
                [
                    "--name",
                    "test-stack",
                    "--timeout",
                    "2.0",
                    "--state-dir",
                    str(state_dir),
                ]
            )
            assert rc == 0
            stop_out = json.loads(capsys.readouterr().out)
            assert stop_out["stopped"][0]["http_shutdown_ok"] is True
            assert stop_out["stopped"][0]["state_removed"] is True
            assert len(shutdown_calls) == 1
            assert load_stack_state("test-stack", state_dir=state_dir) is None
            deadline = time.monotonic() + 5.0
            while proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            assert proc.poll() is not None
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, 9)
            proc.wait(timeout=5.0)


def test_cli_stop_requires_target(capsys: pytest.CaptureFixture[str]) -> None:
    rc = stop.main([])
    assert rc == 2
    assert "specify --name" in capsys.readouterr().err
