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

import logging
import os
import sys


def get_logger(name: str, default_level: str = "WARNING") -> logging.Logger:
    """A logger with its own stderr handler, at RUAINFER_LOGGING_LEVEL or, without the variable, at default_level."""
    # its own handler: the vLLM server module sets the root handler to ERROR in every worker
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(levelname)s:%(asctime)s:%(message)s"))
        logger.addHandler(handler)
        logger.setLevel(os.getenv("RUAINFER_LOGGING_LEVEL", default_level))
        logger.propagate = False

    return logger
