"""Prompt alignment must not change controller inputs or benchmark records."""

import copy
import json

import pytest

from profiling.align_feedback import model_context
from profiling.compare import feedback_policy


def test_feedback_projection_preserves_receipts_and_budgets():
    def sample(seconds, position):
        xyz = [0.0, position, -0.00000001]
        return {
            "session_history": [{"elapsed_s": seconds, "code": "move(xyz=[0.0000004])"}],
            "state": {
                "measurements": [{"molmo_s": seconds / 3, "world_xyz": xyz}],
                "step_feedback": [{"result": {
                    "elapsed_s": seconds,
                    "execution": {"target_xyz": xyz},
                    "native_arguments": {"xyz": xyz},
                }}],
            },
            "limits": {"timeout_s": 8.0, "execution_seconds_per_cell": 600.0},
        }

    a = sample(3.036620579659939, 0.06469823138044853)
    b = sample(2.9174123127013445, 0.06469823138044851)
    original = copy.deepcopy(a)
    view = model_context(a)
    assert a == original
    assert view == model_context(view) == model_context(b)
    assert view != model_context(sample(3, 0.064701))
    assert view["limits"] == original["limits"]
    assert view["session_history"] == [{"code": "move(xyz=[0.0000004])"}]
    assert view["state"]["measurements"] == [{"world_xyz": [0.0, 0.064698, 0.0]}]
    assert "elapsed_s" not in json.dumps(view)
    assert "-0.0" not in json.dumps(view)


def test_compare_rejects_mixed_feedback_policies(tmp_path):
    paths = [tmp_path / k for k in ("stock", "integrated")]
    assert feedback_policy(paths) is None
    for f in paths:
        f.mkdir()
    policy = {"decimals": 6}
    (paths[0] / "feedback_policy.json").write_text(json.dumps(policy))
    with pytest.raises(ValueError, match="policies differ"):
        feedback_policy(paths)
    (paths[1] / "feedback_policy.json").write_text(json.dumps(policy))
    assert feedback_policy(paths) == policy
    (paths[1] / "feedback_policy.json").write_text('{"decimals": 3}')
    with pytest.raises(ValueError, match="policies differ"):
        feedback_policy(paths)


def test_reference_sequences_do_not_shift_between_scopes():
    from profiling.paired_inputs import PairedUUID

    def contact(factory):
        return factory.uuid4()

    def camera(factory):
        return factory.uuid4()

    a = PairedUUID(b"example", "t0-s0")
    b = PairedUUID(b"example", "t0-s0")
    first = contact(a)
    assert contact(b) == first
    camera(a)
    second = contact(a)
    assert second != first and contact(b) == second
    assert contact(PairedUUID(b"example", "t0-s1")) != first


def test_digests_cover_images_and_tools():
    from profiling.paired_inputs import planner_digest

    image = {"type": "image_url", "image_url": {"url": "first"}}
    msg = {"role": "user", "content": [image]}
    request = {"tools": [{"name": "move"}], "messages": [msg]}
    before = planner_digest(request)
    request["tools"][0]["name"] = "stop"
    after = planner_digest(request)
    assert before["body"] != after["body"]
    assert before["images"] == after["images"]
    image["image_url"]["url"] = "second"
    assert after["images"] != planner_digest(request)["images"]
    assert after["body"] != planner_digest(request)["body"]


def test_audit_requires_matching_simulation_records(tmp_path):
    from profiling.check_pair import verify_resets

    paths = [tmp_path / x for x in ("stock", "integrated")]
    for i, path in enumerate(paths):
        path.mkdir()
        (path / "reset_rng.jsonl").write_text(json.dumps(dict(replay=bool(i), state=1)))
        (path / "reset_noise.jsonl").write_text('{"noise": [0]}')
        (path / "contact_ids.jsonl").write_text('{"n": 1, "uuid": "one"}')
    verify_resets(paths)
    (paths[1] / "contact_ids.jsonl").write_text('{"n": 1, "uuid": "two"}')
    with pytest.raises(ValueError, match="contact_ids"):
        verify_resets(paths)
