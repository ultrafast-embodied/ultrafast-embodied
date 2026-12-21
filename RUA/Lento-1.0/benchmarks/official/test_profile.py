"""Synthetic wall-clock checks without a server or GPU."""

from collections import defaultdict
import json
import pytest
from profiling.analyze import bind_vllm, split_gap, motions


def span(lo, hi, **kwargs):
    return dict(start=lo / 1000, end=hi / 1000, ms=hi - lo, **kwargs)


def test_nested_spans_and_observer_are_not_double_counted():
    spans = defaultdict(
        list,
        act=[span(0, 350, tool="move_pose"), span(780, 1300, tool="set_gripper")],
        step=[span(5, 50), span(51, 100), span(1000, 1120)],
        capture=[span(100, 200, capture_ms=95)],
        map=[span(200, 330, timing={"frontend_s": 0.1})],
        observer=[span(205, 400)],
        observer_wait=[span(370, 400)],
        code=[span(0, 350), span(720, 1300)],
        localize=[span(800, 900)],
        ground=[span(810, 890)],
        planner=[span(400, 700, turn=2, other_ms=25, prefill_ms=150, decode_ms=125)],
    )
    acts = motions(spans)
    g = split_gap(*acts, spans)
    assert g["turns"] == [2] and g["legacy"]
    assert g["gap_ms"] == 900 and g["replanning_ms"] == 805
    expected = dict(
        vision=100, map=30, observer_wait=30, code=200, ground=80, localize=20, misc=45
    )
    for key, t in expected.items():
        assert g["stage_" + key] == pytest.approx(t)


def test_recovery_groups_two_requests_with_no_map():
    spans = defaultdict(
        list,
        capture=[span(0, 10, capture_ms=10)],
        planner=[span(20, 70, turn=3), span(80, 90, turn=4)],
    )
    g = split_gap(dict(end=0, tool="a"), dict(start=0.1, tool="b"), spans)
    assert g["turns"] == [3, 4] and g["replanning_ms"] == 90 and not g["legacy"]
    assert g["stage_unmatched"] == 60
    spans["capture"] = []
    assert (
        split_gap(dict(end=0, tool="a"), dict(start=0.1, tool="b"), spans)[
            "replanning_ms"
        ]
        is None
    )


def test_combined_counter_delta_is_not_assigned_to_planner(tmp_path):
    samples = [
        dict(t=0, counters={}),
        dict(
            t=0.9,
            counters=dict(
                request_inference_time_seconds_count=2,
                request_prompt_tokens_sum=1024,
                request_prefill_kv_computed_tokens_sum=512,
            ),
        ),
    ]
    (tmp_path / "counters.jsonl").write_text(
        "".join(json.dumps(s) + "\n" for s in samples)
    )
    p = span(0, 1000, n=1024, k=6, cached=0)
    stats = bind_vllm(tmp_path, [p])
    assert stats["prefix_pct"] == 50 and "cached" not in p


def test_contention_matches_only_post_act_and_clips_rank_zero_overlap():
    from profiling.integrated_report import contention

    post = span(100, 450, mode="post_act")
    spans = dict(observer=[span(0, 90, mode="mid_act"), post])
    preview = dict(
        begin=0.08,
        end=0.5,
        rows=3584,
        reused=3584,
        clock_device=0,
        device_begin_ns=200_000_000,
        device_duration_ns=290_000_000,
    )
    plan = dict(
        role="planner",
        start=0.47,
        ms=1100,
        graph_rows=9216,
        cached=6912,
        n=19600,
        preview=preview,
    )
    obs = dict(
        role="observer",
        start=0.11,
        ms=320,
        n=2700,
        graph_rows=2816,
        k=7,
        device_begin_ns=120_000_000,
        device_duration_ns=300_000_000,
    )
    (result,) = contention([obs, plan], spans)
    assert result["preview_to_response_ms"] == pytest.approx(1490)
    assert result["preview_tail_ms"] == pytest.approx(30)
    assert result["overlap_ms"] == 220
    assert result["observer_padding"] == 116
    assert result["planner_padding"] == 112
    del obs["device_begin_ns"]
    assert "overlap_ms" not in contention([obs, plan], spans)[0]
    assert "observer_ms" not in contention([obs, obs, plan], spans)[0]


def test_per_episode_counters_on_a_persistent_service(tmp_path):
    for name, n in [("begin", 3), ("end", 5)]:
        (tmp_path / ("metrics." + name)).write_text(
            f'vllm:prefix_cache_hits_total{{model="test"}} {n * 128}\n'
            f'vllm:prefix_cache_queries_total{{model="test"}} {n * 512}\n'
            f'vllm:request_inference_time_seconds_count{{model="test"}} {n}\n'
        )
    samples = [
        dict(
            t=i,
            counters=dict(
                request_inference_time_seconds_count=i,
                request_prompt_tokens_sum=i * 512,
                request_prefill_kv_computed_tokens_sum=i * 384,
            ),
        )
        for i in [3, 5]
    ]
    (tmp_path / "counters.jsonl").write_text(
        "".join(json.dumps(s) + "\n" for s in samples)
    )
    result = bind_vllm(tmp_path, [])
    assert result == dict(requests=2, input=1024, cached=256, prefix_pct=25)


def test_mid_act_cancelled_before_dispatch(tmp_path):
    from profiling.analyze import cancelled_mid_checks, intervals

    folder = tmp_path / "evaluation"
    log = folder / "result/stateless/async_observer.jsonl"
    log.parent.mkdir(parents=True)
    verdict = dict(
        request_id="mid_9_2", status="stale", raw_response="",
        summary="Motion ended before mid-ACT inference", cell_index=9, act_index=2,
    )
    log.write_text(json.dumps(verdict) + "\n")
    requests = tmp_path / "requests.jsonl"
    requests.write_text("")
    events = [
        dict(name="act", ev="start", tid=1, t=1.0),
        dict(name="end_motion", ev="start", tid=1, t=2.0),
        dict(name="observer", ev="start", tid=2, t=2.1, mode="mid_act"),
        dict(name="end_motion", ev="end", tid=1, t=2.2, value=[9, 2]),
        dict(name="act", ev="end", tid=1, t=3.0),
    ]
    pending = []
    spans, incomplete = intervals(events, unfinished=pending)
    assert incomplete == {"observer": 1}
    assert cancelled_mid_checks(folder, spans, pending, 1) == [2.1]
    assert not spans["observer"]  # Never synthesize an API call or a duration.
    pending[0]["request_id"] = "mid_9_2"
    assert cancelled_mid_checks(folder, spans, pending, 1) == [2.1]
    requests.write_text(json.dumps(dict(role="observer", start=2.15)))
    with pytest.raises(AssertionError):
        cancelled_mid_checks(folder, spans, pending, 1)
    requests.write_text("")
    log.write_text("")
    with pytest.raises(AssertionError):
        cancelled_mid_checks(folder, spans, pending, 1)
