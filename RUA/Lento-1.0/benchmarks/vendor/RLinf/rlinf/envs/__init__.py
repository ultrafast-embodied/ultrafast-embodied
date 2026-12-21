# Copyright 2025 The RLinf Authors.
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

# Modified for the bundled, LIBERO-only evaluation runtime.
from enum import Enum

from rlinf.utils.robosuite_compat import install_robosuite_egl_device_shim

install_robosuite_egl_device_shim()


class SupportedEnvType(Enum):
    LIBERO = "libero"


def get_env_cls(env_type: str, env_cfg=None):
    SupportedEnvType(env_type)
    from rlinf.envs.sim.libero.libero_env import LiberoEnv

    return LiberoEnv
