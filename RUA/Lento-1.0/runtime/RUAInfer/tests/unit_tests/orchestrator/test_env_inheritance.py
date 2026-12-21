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

"""Unit tests for host environment inheritance in ``ProcessSupervisor``."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from ruainfer.orchestrator import ProcessSpec, ProcessSupervisor


def _run_env_probe(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    inherit_env: bool,
    spec_env: dict[str, str],
) -> dict[str, str]:
    monkeypatch.setenv("RUAINFER_HOST_INHERITED_VAR", "from_host")
    monkeypatch.setenv("RUAINFER_OVERRIDE_VAR", "host_value")
    out_file = tmp_path / f"env_{inherit_env}.json"
    script = (
        "import json, os, sys;"
        "open(sys.argv[1], 'w').write(json.dumps(dict(os.environ)))"
    )
    spec = ProcessSpec(
        name="env-probe",
        command=[sys.executable, "-c", script, str(out_file)],
        env=spec_env,
        inherit_env=inherit_env,
    )
    sup = ProcessSupervisor(use_short_ipc=False)
    proc = sup.add(spec)
    proc.start()
    assert proc._proc is not None
    rc = proc._proc.wait(timeout=10.0)
    sup.stop_all()
    assert rc == 0
    return json.loads(out_file.read_text(encoding="utf-8"))


def test_supervisor_inherits_and_overrides_host_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    child_env = _run_env_probe(
        monkeypatch,
        tmp_path,
        inherit_env=True,
        spec_env={
            "RUAINFER_OVERRIDE_VAR": "role_override",
            "RUAINFER_ROLE_ONLY": "role_val",
        },
    )
    assert child_env["RUAINFER_HOST_INHERITED_VAR"] == "from_host"
    assert child_env["RUAINFER_OVERRIDE_VAR"] == "role_override"
    assert child_env["RUAINFER_ROLE_ONLY"] == "role_val"


def test_supervisor_can_disable_host_env_inheritance(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    minimal_env = {
        k: os.environ[k]
        for k in ("PATH", "LD_LIBRARY_PATH", "PYTHONHOME")
        if k in os.environ
    }
    minimal_env["RUAINFER_ROLE_ONLY"] = "isolated"
    child_env = _run_env_probe(
        monkeypatch,
        tmp_path,
        inherit_env=False,
        spec_env=minimal_env,
    )
    assert "RUAINFER_HOST_INHERITED_VAR" not in child_env
    assert "RUAINFER_OVERRIDE_VAR" not in child_env
    assert child_env["RUAINFER_ROLE_ONLY"] == "isolated"
