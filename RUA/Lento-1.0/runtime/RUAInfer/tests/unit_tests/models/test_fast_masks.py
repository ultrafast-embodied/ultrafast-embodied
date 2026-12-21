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

"""Mask proposal controls."""

import numpy as np
import pytest

from ruainfer.models.fast_perception import _mask_options, _select_masks


def test_select_masks():
    """Keep depth paired and apply strict IoU suppression after area filtering."""
    a = np.array([[1, 1], [0, 0]], dtype=bool)
    b = np.array([[1, 0], [0, 0]], dtype=bool)
    full = np.ones_like(a)
    rows = [(a, 0.4, a), (b, 0.3, b), (a, 0.9, b), (full, 1.0, full)]
    assert _select_masks(rows, *_mask_options({})) is rows
    assert [r[1] for r in _select_masks(rows, 0.5, 1)] == [0.4, 0.3, 0.9]
    result = _select_masks(rows, 0.5, 0.5)
    assert [r[1] for r in result] == [0.9, 0.3]
    assert result[0][2] is b
    assert len(_select_masks(rows, 0.5, 0.49)) == 1
    assert not _select_masks(rows, 0.1, 0.7)


@pytest.mark.parametrize(
    "args", [{"max_mask_area_ratio": 0}, {"mask_nms_iou": 1.1}, {"mask_nms_iou": False}]
)
def test_invalid_mask_options(args):
    """Validate thresholds."""
    with pytest.raises(ValueError):
        _mask_options(args)
