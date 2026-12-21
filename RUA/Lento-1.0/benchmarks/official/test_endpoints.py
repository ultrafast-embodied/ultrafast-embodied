"""CPU checks for the wire contract. No simulator or weights needed."""

from io import BytesIO
import json
from threading import Thread
from types import SimpleNamespace
from urllib.request import urlopen

from PIL import Image
import pytest
from chat import MODEL, completion, unpack
from server import (
    ChatHandler,
    Grounder,
    GrounderGateway,
    Segmenter,
    segmenter_gateway,
    ThreadingHTTPServer,
)
from rolling import suffix_rows


@pytest.fixture(autouse=True)
def loopback(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")


@pytest.mark.parametrize("source", ["x = 1", "x = 1\n", "\nx = 1  \n\n"])
def test_official_planner_round_trip(tmp_path, source):
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider
    from rpent.stateless.backends import ApiStatelessBackend
    from rpent.stateless.contracts import TurnImage

    def chat(body, *, post_act):
        assert post_act is False
        messages, views, tools, limit = unpack(body)
        assert tools[0]["function"]["name"] == "python"
        assert len(views) == 2 and limit == 8192
        assert all(im.size == (512, 512) for im in views)
        assert [m["role"] for m in messages] == ["system", "user"]
        return completion(
            f"<tool_call>\n<function=python>\n<parameter=code>\n{source}\n</parameter>\n</function>\n</tool_call>",
            1024,
            20,
            512,
            planner=True,
            limit=limit,
        )

    with ThreadingHTTPServer(("127.0.0.1", 0), ChatHandler) as httpd:
        httpd.runtime = SimpleNamespace(chat=chat)
        Thread(target=httpd.serve_forever, daemon=True).start()
        provider = OpenAIProvider(
            base_url=f"http://127.0.0.1:{httpd.server_port}/v1", api_key="EMPTY"
        )
        backend = ApiStatelessBackend(
            model=OpenAIChatModel(MODEL, provider=provider), output_dir=tmp_path
        )
        stream = BytesIO()
        Image.new("RGB", (512, 512)).save(stream, "PNG")
        try:
            result = backend.submit_turn(
                turn=1,
                next_cell_index=1,
                system_prompt="Test",
                user_text="Observe",
                images=[
                    TurnImage(name, stream.getvalue())
                    for name in ("agentview", "wrist")
                ],
                timeout_s=10,
            )
            assert result.code == source, result.error
            assert (
                result.input_tokens,
                result.cached_input_tokens,
                result.output_tokens,
            ) == (1024, 512, 20)
        finally:
            backend.close()
            httpd.shutdown()


@pytest.mark.parametrize(
    "gw,adapter", [(GrounderGateway, Grounder), (segmenter_gateway, Segmenter)]
)
def test_rpc_health(gw, adapter):
    with gw(adapter(None), host="127.0.0.1", port=0) as srv:
        with urlopen(srv.url + "/health", timeout=3) as r:
            assert json.load(r)["ok"]


def test_observer_images_match_qwen_processor():
    import base64
    import numpy as np
    import torch
    from transformers import Qwen2VLImageProcessor
    from watch import _picture

    # RPent sends the before/after camera pairs as four inline 336px JPEGs.
    rng = np.random.default_rng(7)
    original, parts = [], []
    for _ in range(4):
        frame = Image.fromarray(rng.integers(0, 256, (336, 336, 3), dtype=np.uint8))
        stream = BytesIO()
        frame.save(stream, "JPEG")
        original.append(Image.open(stream).convert("RGB"))
        uri = "data:image/jpeg;base64," + base64.b64encode(stream.getvalue()).decode()
        parts.append(dict(type="image_url", image_url=dict(url=uri)))
    _, views, _, _ = unpack(dict(model=MODEL, messages=[dict(role="user", content=parts)]))
    assert [view.size for view in views] == [(320, 320)] * 4
    for part, view in zip(parts, views, strict=True):
        assert _picture(part["image_url"]["url"]).tobytes() == view.tobytes()
    proc = Qwen2VLImageProcessor(patch_size=16, merge_size=2)
    expected = proc(images=original, return_tensors="pt")
    actual = proc(images=views, return_tensors="pt")
    assert actual.image_grid_thw.tolist() == [[1, 20, 20]] * 4
    assert torch.equal(actual.pixel_values, expected.pixel_values)


def test_observer_format_and_window():
    r = completion('{"anomaly":false}<|im_end|>', 1024, 6, 0, planner=False, limit=96)
    assert json.loads(r["choices"][0]["message"]["content"]) == {"anomaly": False}
    for hit in range(0, 56832 - 512, 256):
        assert hit + suffix_rows(56831, hit, 56832) == 56832


def test_invalid_env_success_excluded(tmp_path):
    from check import check

    def put(file, body):
        target = tmp_path / file
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(body))

    task = dict(suite="libero_10", task=0, seed=0)
    cmd = ["--suite", "libero_10", "--task", "0", "--seed", "0"]
    put("manifest.json", {"roles": {}})
    put("dry_run.json", {"command": cmd})
    put(
        "e2e_run_summary.json",
        dict(
            command=cmd,
            status="ok",
            returncode=0,
            stack={"roles": {}, "stack": "lento"},
        ),
    )
    put(
        "result/result.json",
        dict(
            task=task,
            success=True,
            environment_success=True,
            valid=False,
            termination_reason="native_task_success",
            stop_info=dict(execution_certain=False),
            planner_error=False,
        ),
    )
    put("result/stateless/report.json", dict(turns=1, calls=1, elapsed_s=10, tokens={}))
    result = check(tmp_path)
    assert result["success"] and not result["eligible_for_aggregation"]
    put("dry_run.json", {"command": ["different"]})
    with pytest.raises(ValueError, match="dry run"):
        check(tmp_path)


def test_segmenter_response_preserves_every_mask():
    import numpy as np
    from probe_masks import Segmenter as SyntheticSegmenter, SegmenterClient

    with segmenter_gateway(SyntheticSegmenter(), host="127.0.0.1", port=0) as srv:
        client = SegmenterClient(srv.url)
        try:
            rgb = np.zeros((512, 512, 3), dtype=np.uint8)
            result = client.perceive("test", [dict(camera="agentview", rgb=rgb)])
            assert len(result.frames[0]) == 24
            for index, region in enumerate(result.frames[0]):
                expected = np.zeros(rgb.shape[:2], dtype=bool)
                expected[index] = True
                np.testing.assert_array_equal(region.valid_mask, expected)
        finally:
            client.close()
