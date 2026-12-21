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

"""Deployment-specific SigLIP distractors."""

import pytest

from ruainfer.models.fast_perception import NEGATIVE_PROMPTS, _negative_prompts


def test_distractors():
    """Override negatives without changing the original prompt list."""
    custom = ["a blank wall", "a shelf"]
    assert _negative_prompts({"negative_prompts": custom}) == custom
    assert _negative_prompts({}) == list(NEGATIVE_PROMPTS)


@pytest.mark.parametrize("value", ["wall", [], [None], [" "]])
def test_bad_distractors(value):
    """Reject malformed prompt lists."""
    with pytest.raises(ValueError):
        _negative_prompts({"negative_prompts": value})
