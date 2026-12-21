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

"""Command-line entrypoints for RUAInfer."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ruainfer.cli.main import build_parser as build_parser
    from ruainfer.cli.main import main as main

__all__ = ["build_parser", "main"]


def __getattr__(name: str) -> Any:
    """Resolve CLI entrypoints lazily to avoid eager submodule imports."""
    if name in __all__:
        cli_main = import_module("ruainfer.cli.main")
        return getattr(cli_main, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
