"""Exercise the opt-in transport without loading a model or allocating GPU memory."""

import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from integrated import Integrated, decode_frames
from server import ChatHandler, ThreadingHTTPServer
from rpent.stateless import ultrafast_bridge as bridge


def test_rgbd_roundtrip_and_map_identity(monkeypatch):
    frames = []
    for i, camera in enumerate(("agentview", "wrist")):
        rgb = np.full((512, 512, 3), i + 2, np.uint8)
        depth = np.full((512, 512), i + 0.5, np.float32)
        frames.append(
            SimpleNamespace(
                camera=camera,
                rgb=rgb,
                depth_meters=depth,
                world_xyz=bridge.RemoteCloud(depth, np.eye(3), np.eye(4)),
            )
        )
    seen = []

    def dispatch(op, raw):
        assert op == "map"
        header, data = raw.split(b"\n", 1)
        meta = json.loads(header)
        seen.append(meta["oid"])
        for i, (camera, info, rgb, depth) in enumerate(decode_frames(meta, data)):
            f = frames[i]
            assert camera == f.camera and info == f.world_xyz.meta
            np.testing.assert_array_equal(rgb, f.rgb)
            np.testing.assert_array_equal(depth, f.depth_meters)
        return dict(
            observation_id=meta["oid"],
            objects=[dict(id="a")],
            relations=[],
            refresh_count=1,
            timing={},
        )

    http = bridge.http.client.HTTPConnection
    with ThreadingHTTPServer(("127.0.0.1", 0), ChatHandler) as srv:
        srv.runtime = SimpleNamespace(integrated=SimpleNamespace(dispatch=dispatch))
        monkeypatch.setattr(
            bridge.http.client,
            "HTTPConnection",
            lambda host, port, timeout: http(host, srv.server_port, timeout=timeout),
        )
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            obs = SimpleNamespace(
                episode_id="test",
                observation_id="o1",
                frames=frames,
                capture_s=0.1,
                _png_cache=None,
            )
            owner = bridge.RemoteMap()
            view = owner.refresh(obs)
            assert owner.refresh(obs) == view and view["objects"] == [{"id": "a"}]
            assert seen == ["o1"]
        finally:
            srv.shutdown()


def test_stale_cloud_reprojects_original_frame(monkeypatch):
    depth = np.full((512, 512), 0.5, np.float32)
    original = bridge.RemoteCloud(depth, np.eye(3), np.eye(4))
    server = Integrated.__new__(Integrated)
    server.clouds = {"newer": object()}
    server.rt = SimpleNamespace(record=lambda *a, **kw: None)

    def project(info, raw):
        assert info == original.meta
        np.testing.assert_array_equal(raw, depth)

        def locate(row, col, offset):
            assert (row, col) == (3, 4)
            point = np.array([1.0, 2.0, raw[row, col]])
            return point, (point + offset).tolist()

        return SimpleNamespace(locate_target=locate)

    server.project = project
    monkeypatch.setattr(
        bridge,
        "request",
        lambda op, meta, buffers=(): server.target(
            meta, buffers[0].tobytes() if buffers else b""
        ),
    )
    point, target = original.locate_target(3, 4, [0, 0, 0.25])
    assert point.tolist() == [1, 2, 0.5] and target == [1, 2, 0.75]
    assert list(server.clouds) == ["newer"]


def test_bad_frame_size():
    with pytest.raises(ValueError):
        list(decode_frames({"clouds": [{}, {}]}, b"bad"))


def test_preview_is_text_only_and_not_a_completion(monkeypatch):
    seen = []
    monkeypatch.setattr(bridge, "request", lambda op, meta: seen.append((op, meta)))
    view = SimpleNamespace(label="camera")
    bridge.preview_turn(2, "instructions", "context", [view])
    assert not seen
    bridge.preview_turn(2, "instructions", "context", [view, view])
    ((op, meta),) = seen
    assert op == "preview" and meta["turn"] == 2
    assert sum(p["type"] == "image" for p in meta["messages"][1]["content"]) == 2
    assert "image_url" not in json.dumps(meta)
    assert meta["tools"][0]["function"]["name"] == "python"


def test_preview_is_not_a_cache_hit(tmp_path):
    from profiling.analyze import bind_ultrafast

    # Only the first two full blocks survive a revised prompt.
    row = dict(
        role="planner",
        n=8192,
        k=11,
        cached=512,
        start=1.1,
        first_ms=50,
        last_ms=100,
        resident=False,
        proposed=14,
        accepted=9,
        graph_rows=7168,
        preview=dict(first_ms=30, rows=4096, reused=512, unchanged=False),
    )
    folder = tmp_path / "evaluation"
    folder.mkdir()
    (tmp_path / "requests.jsonl").write_text(json.dumps(row) + "\n")
    call = dict(n=row["n"], k=row["k"], cached=row["cached"], start=1, end=2)
    engine = bind_ultrafast(folder, [call])
    assert engine["cached"] == 512
    assert call["preview_reused"] == 512 and call["preview_unchanged"] is False
    assert call["prefill_ms"] == 50 and call["preview_ms"] == 30


def test_invalid_depth_does_not_publish_target(monkeypatch):
    cloud = bridge.RemoteCloud(np.zeros((512, 512), np.float32), np.eye(3), np.eye(4))
    monkeypatch.setattr(bridge, "request", lambda op, meta: dict(valid=False))
    point, target = cloud.locate_target(0, 0, None)
    assert np.isnan(point).all() and target is None


def test_prewarm_covers_filtered_map_suffix():
    from server import Runtime

    layouts, warmed = [], []

    def chat(messages, views, *, limit, window, warm_rows):
        assert [view.size for view in views] == [(320, 320)] * 4
        assert limit == 1 and window == 8192
        warmed.append(warm_rows)

    service = SimpleNamespace(
        rolling=SimpleNamespace(warmup=layouts.extend),
        observer=SimpleNamespace(image_side=320, buckets=(1536, 1792, 8192), chat=chat),
    )
    Runtime.warmup(service)
    assert warmed == [1536, 1792]
    assert layouts == list(range(1024, 20481, 1024))
