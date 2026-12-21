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

"""Unit tests for ``ruainfer.protocol`` schemas, dual-codec, SHM, and RPC."""

from __future__ import annotations

from pathlib import Path

import httpx
import numpy as np
import pytest

from ruainfer.core.errors import CodecError, RpcError
from ruainfer.protocol import (
    ActionPrediction,
    AMModelMeta,
    CustomResult,
    GroundResult,
    PerceiveFrame,
    PerceiveResult,
    SegmentResult,
    VerifyResult,
)
from ruainfer.utils.rpc import (
    JSON_CONTENT_TYPE,
    MSGPACK_CONTENT_TYPE,
    RpcClient,
    RpcServer,
    ShmArena,
    ShmReaderCache,
    decode_payload,
    encode_payload,
    is_shm_available,
)


def test_schemas_roundtrip_and_pixel_validation() -> None:
    gr = GroundResult(
        found=True,
        point_xy=[120, 45],
        points_xy=[[120, 45], [30, 80]],
        box_xyxy=[10, 20, 200, 150],
        confidence=0.95,
    )
    assert GroundResult.from_dict(gr.to_dict()) == gr

    with pytest.raises(ValueError):
        GroundResult(found=True, point_xy=[1, 2, 3])
    with pytest.raises(ValueError):
        SegmentResult(found=True, boxes_xyxy=[[1, 2, 3]])

    vr = VerifyResult(match=True, confidence=0.88, point_xy=[64.5, 32.0])
    assert VerifyResult.from_dict(vr.to_dict()) == vr

    img = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
    depth = np.ones((2, 4), dtype=np.float32)
    frame = PerceiveFrame(camera_id="front", image=img, depth=depth, timestamp_s=1.25)
    wire = frame.to_dict()
    assert set(wire) == {
        "camera_id",
        "image",
        "depth",
        "intrinsics",
        "pose",
        "timestamp_s",
        "extra",
    }
    assert "rgb" not in wire
    assert "valid_depth" not in wire
    assert "camera" not in wire
    frame_rt = PerceiveFrame.from_dict(wire)
    np.testing.assert_array_equal(frame_rt.image, img)
    assert frame_rt.depth is not None
    np.testing.assert_array_equal(frame_rt.depth, depth)

    pr = PerceiveResult(
        observation_id="obs-1",
        masks=np.ones((2, 4, 4), dtype=bool),
        boxes_xyxy=[[0, 0, 3, 3]],
        scores=[0.9],
        labels=["mug"],
    )
    pr_rt = PerceiveResult.from_dict(pr.to_dict())
    assert pr_rt.observation_id == "obs-1"
    assert pr_rt.masks is not None
    np.testing.assert_array_equal(pr_rt.masks, pr.masks)

    meta = AMModelMeta(action_dim=7, action_horizon=8, image_keys=["agentview"])
    assert AMModelMeta.from_dict(meta.to_dict()) == meta

    pred = ActionPrediction(actions=np.zeros((8, 7), dtype=np.float32), horizon=8)
    pred_rt = ActionPrediction.from_dict(pred.to_dict())
    np.testing.assert_array_equal(pred_rt.actions, pred.actions)

    custom = CustomResult(ok=True, payload={"count": 3})
    assert CustomResult.from_dict(custom.to_dict()) == custom


@pytest.mark.parametrize("content_type", [JSON_CONTENT_TYPE, MSGPACK_CONTENT_TYPE])
def test_dual_codec_roundtrip(content_type: str) -> None:
    arr = np.arange(30, dtype=np.float32).reshape(2, 3, 5)
    payload = {
        "method": "segmenter.segment",
        "kwargs": {"image": arr, "point_xy": [10.0, 20.0]},
    }
    raw = encode_payload(payload, content_type)
    decoded = decode_payload(raw, content_type)
    assert decoded["method"] == "segmenter.segment"
    assert decoded["kwargs"]["point_xy"] == [10.0, 20.0]
    np.testing.assert_array_equal(decoded["kwargs"]["image"], arr)


def test_shm_arena_and_cleanup() -> None:
    if not is_shm_available():
        pytest.skip("/dev/shm not available")
    arena = ShmArena(slot_bytes=1024 * 1024, num_slots=2, threshold_bytes=128)
    reader = ShmReaderCache(max_entries=2)
    arr = np.random.default_rng(0).integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    raw = encode_payload({"frame": arr}, MSGPACK_CONTENT_TYPE, shm_arena=arena)
    assert arena.filename is not None
    shm_file = Path("/dev/shm") / arena.filename
    assert shm_file.exists()
    # Wire payload stays tiny because pixel bytes live in /dev/shm.
    assert len(raw) < 512

    decoded = decode_payload(raw, MSGPACK_CONTENT_TYPE, shm_reader=reader)
    np.testing.assert_array_equal(decoded["frame"], arr)

    reader.close()
    arena.close()
    assert not shm_file.exists()


def test_unsafe_shm_handle_rejected() -> None:
    with pytest.raises(CodecError):
        decode_payload(
            encode_payload(
                {
                    "bad": {
                        "__shm__": True,
                        "name": "../etc/passwd",
                        "shape": [1],
                        "dtype": "uint8",
                    }
                },
                MSGPACK_CONTENT_TYPE,
            ),
            MSGPACK_CONTENT_TYPE,
        )


def test_rpc_server_and_client_json_msgpack_and_shm() -> None:
    def ground(image: np.ndarray, query: str) -> dict:
        h, w = image.shape[:2]
        return GroundResult(
            found=True,
            point_xy=[w / 2.0, h / 2.0],
            raw_text=query,
        ).to_dict()

    def echo_mask(image: np.ndarray) -> dict:
        mask = np.ones((1, image.shape[0], image.shape[1]), dtype=np.uint8)
        return SegmentResult(found=True, masks=mask, scores=[0.99]).to_dict()

    with RpcServer(role="grounder", enable_shm_responses=True) as server:
        server.register("grounder.ground", ground)
        server.register("segmenter.segment", echo_mask)

        img = np.zeros((256, 256, 3), dtype=np.uint8)
        for codec in ("json", "msgpack"):
            with RpcClient(
                server.url, codec=codec, enable_shm=(codec == "msgpack")
            ) as client:
                health = client.health()
                assert health["ok"] is True
                assert health["role"] == "grounder"
                res = client.call("grounder.ground", image=img, query="red mug")
                assert res["found"] is True
                assert res["point_xy"] == [128.0, 128.0]
                seg = client.call("segmenter.segment", image=img)
                assert seg["masks"].shape == (1, 256, 256)

        with RpcClient(server.url, codec="json") as client:
            with pytest.raises(RpcError) as exc_info:
                client.call("grounder.nonexistent")
            assert exc_info.value.status_code == 404
            assert exc_info.value.code == "method_not_found"

        # Verify POST / also works as documented.
        resp = httpx.post(
            f"{server.url}/",
            content=encode_payload(
                {"method": "grounder.ground", "kwargs": {"image": img, "query": "cup"}},
                JSON_CONTENT_TYPE,
            ),
            headers={"Content-Type": JSON_CONTENT_TYPE},
            trust_env=False,
        )
        assert resp.status_code == 200
        assert resp.json()["result"]["point_xy"] == [128.0, 128.0]


def test_rpc_unix_domain_socket(tmp_path: Path) -> None:
    sock_path = tmp_path / "rpc.sock"
    with RpcServer(role="custom", unix_socket=sock_path) as server:
        server.register("custom.ping", lambda value: {"pong": value})
        with RpcClient(server.url, codec="msgpack") as client:
            assert client.health()["role"] == "custom"
            assert client.call("custom.ping", value=42) == {"pong": 42}
    assert not sock_path.exists()


def test_rpc_server_distinguishes_signature_typeerror_400_from_internal_typeerror_500() -> (
    None
):
    def add(a: int, b: int) -> int:
        return a + b

    def internal_type_bug(x: int) -> int:
        return x + "not-an-int"  # type: ignore[operator]

    def bad_value(x: int) -> int:
        raise ValueError(f"invalid x={x}")

    with RpcServer(role="custom") as server:
        server.register("custom.add", add)
        server.register("custom.bug", internal_type_bug)
        server.register("custom.bad_val", bad_value)

        with RpcClient(server.url, codec="json") as client:
            assert client.call("custom.add", a=2, b=3) == 5

            with pytest.raises(RpcError) as missing_arg_exc:
                client.call("custom.add", a=2)
            assert missing_arg_exc.value.status_code == 400
            assert missing_arg_exc.value.code == "invalid_arguments"

            with pytest.raises(RpcError) as extra_arg_exc:
                client.call("custom.add", a=2, b=3, unexpected=9)
            assert extra_arg_exc.value.status_code == 400
            assert extra_arg_exc.value.code == "invalid_arguments"

            with pytest.raises(RpcError) as runtime_type_exc:
                client.call("custom.bug", x=1)
            assert runtime_type_exc.value.status_code == 500
            assert runtime_type_exc.value.code == "internal_error"

            with pytest.raises(RpcError) as value_exc:
                client.call("custom.bad_val", x=1)
            assert value_exc.value.status_code == 400
            assert value_exc.value.code == "invalid_arguments"
