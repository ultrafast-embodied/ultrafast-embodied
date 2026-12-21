"""Require complete control-step observation evidence in addition to native validity."""
from collections import Counter, defaultdict, deque
import json
import math
from pathlib import Path
import re
import sys


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def verify(folder):
    case = json.loads((folder / "checked.json").read_text())["task"]
    name = f"{case['suite']}-t{case['task']}-s{case['seed']}"
    policy = json.loads((folder / "protocol.json").read_text())
    if policy != dict(protocol="step-v1", case=name, replay=False):
        raise ValueError("Unexpected observer protocol or case")
    root = folder / "result/stateless"
    stats = json.loads((root / "report.json").read_text())["async_observer"]
    if (not stats["enable_mid_act_observer"] or stats["mid_act_min_steps"] != 4
            or stats["mid_act_stride"] != 3 or stats["mid_act_confirm_count"] != 2
            or stats["mid_act_skip_tools"] != ["set_gripper"]):
        raise ValueError("Observer settings changed")
    steps = Counter()
    expected = []
    for cell, act, step in json.loads((folder / "observation_steps.json").read_text()):
        steps[cell, act] += 1
        if step != steps[cell, act]:
            raise ValueError(f"Missing or repeated control step in {cell}/{act}")
        if step >= 4 and (step - 4) % 3 == 0:
            expected.append((cell, act, step))

    verdicts = rows(root / "async_observer.jsonl")
    mid = [row for row in verdicts if row["request_id"].startswith("mid_")]
    observed = []
    windows = defaultdict(lambda: deque(maxlen=3))
    for row in mid:
        match = re.fullmatch(r"mid_(\d+)_(\d+)_s(\d+)_\w+", row["request_id"])
        if not match:
            raise ValueError("Invalid mid-ACT request ID")
        cell, act, step = map(int, match.groups())
        observed.append((cell, act, step))
        window = windows[cell, act]
        window.append(row["anomaly"])
        if sum(window) >= 2:
            raise ValueError(f"Confirmed mid-motion anomaly at {cell}/{act}, step {step}")
    if (not expected or expected != observed or sum(steps.values()) != stats["mid_act_steps_received"]
            or len(mid) != stats["mid_act_scheduled"] or len(mid) != stats["mid_act_submitted"]):
        raise ValueError(f"Control steps and verdicts differ ({len(expected)} expected, {len(mid)} logged)")
    requests = [row for row in rows(folder / "events.jsonl")
                if row["name"] == "observer" and row["ev"] == "start" and row["mode"] == "mid_act"]
    if ([r["request_id"] for r in requests] != [r["request_id"] for r in mid]
            or any(r["cameras"] != ["agentview", "eye_in_hand"]
                   or not math.isfinite(r["finger_gap_m"]) for r in requests)):
        raise ValueError("Missing Observer request, paired views or gripper telemetry")
    if (sum(v["anomaly"] for v in mid) != stats["mid_act_unconfirmed_anomalies"]
            or stats["in_flight"] or stats["errors"] or stats["stale"] or stats["mid_act_anomalies"]
            or stats["submitted"] + len(mid) != stats["completed"] or len(verdicts) != stats["completed"]
            or any(row["status"] not in ("ok", "anomaly") for row in verdicts)):
        raise ValueError("Incomplete, stale or interrupted Observer checks")
    return dict(protocol="step-v1", scheduled=len(expected), verified=len(mid),
                unconfirmed=stats["mid_act_unconfirmed_anomalies"])


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    result = verify(directory)
    (directory / "observer_check.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Verified Observer", result)
