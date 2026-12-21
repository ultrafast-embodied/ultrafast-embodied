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

"""Package discovery configuration for RUAInfer."""

from setuptools import find_packages, setup

_SOURCE_PACKAGES = ["ruainfer", "ruainfer.*"]
_EXCLUDED_PACKAGES = ["tests*", "docs*", "benchmarks*", "configs*", "scripts*"]

setup(packages=find_packages(include=_SOURCE_PACKAGES, exclude=_EXCLUDED_PACKAGES))
