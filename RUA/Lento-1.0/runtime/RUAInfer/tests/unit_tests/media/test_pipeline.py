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

"""Unit tests for the RUAInfer ingress media pipeline."""

from __future__ import annotations

import numpy as np

from ruainfer.media import IngressMediaPipeline


def test_ingress_numpy_resize_dedup_and_cached_data_url() -> None:
    """Ingesting numpy arrays resizes cleanly and caches encoded data URLs."""
    pipe = IngressMediaPipeline(max_encode_cache_entries=16)
    img = np.zeros((16, 32, 3), dtype=np.uint8)
    img[:, :, 0] = 200

    frame = pipe.ingest(img, camera="front", max_side=16)
    assert frame.width == 16
    assert frame.height == 8
    assert pipe.to_rgb_array(frame).shape == (8, 16, 3)

    url1 = pipe.to_data_url(frame, max_side=16, image_format="png")
    url2 = pipe.to_data_url(frame, max_side=16, image_format="png")
    assert url1.startswith("data:image/")
    assert ";base64," in url1
    assert url1 == url2
    assert pipe.stats()["encode_cache_hits"] == 1
