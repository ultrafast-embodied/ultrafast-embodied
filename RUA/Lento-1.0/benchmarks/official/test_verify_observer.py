"""Reject incomplete traces even if the environment reports success."""
import json

import pytest
from verify_observer import verify


def trace(folder):
    root = folder / "result/stateless"
    root.mkdir(parents=True)
    case = dict(suite="libero_10", task=0, seed=0)
    (folder / "checked.json").write_text(json.dumps(dict(task=case, success=True)))
    (folder / "protocol.json").write_text(json.dumps(
        dict(protocol="step-v1", case="libero_10-t0-s0", replay=False)))
    steps = [[1, 1, i] for i in range(1, 9)]
    (folder / "observation_steps.json").write_text(json.dumps(steps))
    stats = dict(enable_mid_act_observer=True, mid_act_min_steps=4, mid_act_stride=3,
                 mid_act_confirm_count=2, mid_act_skip_tools=["set_gripper"],
                 mid_act_steps_received=8, mid_act_scheduled=2, mid_act_submitted=2,
                 mid_act_anomalies=0, mid_act_unconfirmed_anomalies=0, in_flight=0,
                 errors=0, stale=0, submitted=1, completed=3)
    (root / "report.json").write_text(json.dumps(dict(async_observer=stats)))
    with (root / "async_observer.jsonl").open("w") as log, (folder / "events.jsonl").open("w") as events:
        for step in (4, 7):
            uid = f"mid_0001_0001_s{step:04d}_abcdef"
            print(json.dumps(dict(request_id=uid, status="ok", anomaly=False)), file=log)
            print(json.dumps(dict(name="observer", ev="start", mode="mid_act", request_id=uid,
                                  cameras=["agentview", "eye_in_hand"], finger_gap_m=0.05)), file=events)
        print(json.dumps(dict(request_id="obs_0001_0001_abcdef", status="ok")), file=log)
    return root


def test_complete_trace(tmp_path):
    trace(tmp_path)
    assert verify(tmp_path)["verified"] == 2


@pytest.mark.parametrize("file,old,new", [
    ("protocol.json", "false", "true"),
    ("observation_steps.json", "[1, 1, 6], ", ""),
    ("events.jsonl", "eye_in_hand", "agentview"),
    ("result/stateless/async_observer.jsonl", "s0007", "s0008"),
    ("result/stateless/async_observer.jsonl", "ok", "stale"),
    ("result/stateless/async_observer.jsonl", "false", "true"),
    ("result/stateless/report.json", '"mid_act_confirm_count": 2', '"mid_act_confirm_count": 3'),
    ("result/stateless/report.json", '"mid_act_anomalies": 0', '"mid_act_anomalies": 1'),
])
def test_reject_unsafe_trace(tmp_path, file, old, new):
    trace(tmp_path)
    p = tmp_path / file
    data = p.read_text()
    assert old in data
    p.write_text(data.replace(old, new))
    with pytest.raises(ValueError):
        verify(tmp_path)
