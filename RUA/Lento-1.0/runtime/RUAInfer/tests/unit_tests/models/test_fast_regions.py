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

"""Region budgets for the PyTorch segmenter."""

import pytest

from ruainfer.models.fast_perception import _region_options
from ruainfer.models.perception_common import filter_and_cap_regions


def test_frame_budget():
    """Filter before ranking and keep labels and masks together."""
    rows = [
        {
            "label": {"category": label, "region_id": f"r{i}"},
            "matching": {"cosine_margin": margin},
            "score": score,
            "valid_mask": i,
        }
        for i, (label, margin, score) in enumerate(
            [
                ("unknown", 1, 1),
                ("cup", 0.1, 0.9),
                ("can", 0.3, 0.4),
                ("plate", 0.3, 0.8),
                ("box", 0.2, 0.95),
            ]
        )
    ]
    assert _region_options({}) == (True, 0)
    assert (
        filter_and_cap_regions(rows, include_unknown=True, max_regions_per_frame=0)
        is rows
    )
    kept = filter_and_cap_regions(rows, include_unknown=False, max_regions_per_frame=2)
    assert [r["valid_mask"] for r in kept] == [3, 2]
    assert [r["label"]["region_id"] for r in kept] == ["r0", "r1"]
    assert rows[3]["label"]["region_id"] == "r3"
    assert not filter_and_cap_regions(
        rows[:1], include_unknown=False, max_regions_per_frame=0
    )


@pytest.mark.parametrize(
    "args",
    [
        {"include_unknown": "false"},
        {"max_regions_per_frame": -1},
        {"max_regions_per_frame": True},
    ],
)
def test_invalid_region_options(args):
    """Reject ambiguous settings."""
    with pytest.raises(ValueError):
        _region_options(args)
