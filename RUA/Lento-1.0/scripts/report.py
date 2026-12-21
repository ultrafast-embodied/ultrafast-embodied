"""Check archived task 0 step-v1 pairs independently of the all-task results."""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parents[1] / "benchmarks/results/a800/step-v1"
STACKS = {"vllm": "lento", "rua": "lento-integrated"}
LABELS = ("Action gap including capture", "Planner prefill", "Planner decode",
          "Replanning excluding capture", "Episode (s)")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def timings(episode, gaps, planner):
    obs = episode["observer"]
    stop = episode["stop_info"]
    require(episode["task"] == {"suite": "libero_10", "task": 0, "seed": 0}
            and episode["stack"] == STACKS[episode["backend"]]
            and episode["exit_status"] == 0 and not episode["planner_error"]
            and episode["termination_reason"] == "native_task_success"
            and all(episode[k] for k in ("success", "environment_success", "valid",
                                         "eligible_for_aggregation"))
            and all(stop[k] for k in ("execution_certain", "result_delivery_complete",
                                      "cleanup_complete"))
            and not stop["process_interrupted"], "Episode failed validation")
    require(obs["protocol"] == "step-v1" and obs["scheduled"] == obs["verified"] > 0
            and not any(obs[k] for k in ("errors", "stale", "unconfirmed", "mid_act_anomalies",
                                          "mid_act_cell_interrupts")), "Invalid Observer record")
    require([int(g["gap"]) for g in gaps] == list(range(1, 17)), "Missing or reordered gap")
    require([int(p["turn"]) for p in planner] == list(range(1, 14)), "Missing or duplicate turn")
    selected = [g for g in gaps if json.loads(g["turns"])][:5]
    require([int(g["gap"]) for g in selected] == episode["first5"] == [1, 2, 4, 5, 6],
            "Incorrect first five replans")
    rows = []
    turns = set()
    for gap in selected:
        ids = json.loads(gap["turns"])
        require(len(ids) == int(gap["planner_calls"]) == 1 and ids[0] not in turns
                and 1 <= ids[0] <= len(planner), "Expected one unique planner call")
        turns.add(ids[0])
        call = planner[ids[0] - 1]
        duration = float(gap["gap_ms"])
        net = duration - float(gap["capture_ms"])
        require(int(call["requests"]) == 1 and math.isclose(net, float(gap["replanning_ms"])),
                "Invalid request count or capture time")
        values = (duration, float(call["prefill_ms"]), float(call["decode_ms"]), net)
        require(all(math.isfinite(t) and t > 0 for t in values), "Invalid latency")
        rows.append(values)
    return [mean(column) for column in zip(*rows)] + [episode["elapsed_s"]]


def compute(folder=DATA):
    expected = {(n, b) for n in (1, 2, 3) for b in STACKS}
    samples = []
    for name in ("gaps", "planner"):
        by_run = defaultdict(list)
        with (folder / f"{name}.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                by_run[int(row["run"]), row["backend"]].append(row)
        require(set(by_run) == expected, f"Incomplete {name} file")
        samples.append(by_run)
    data = {}
    for episode in json.loads((folder / "episodes.json").read_text()):
        key = episode["run"], episode["backend"]
        require(key in expected and key not in data, "Unknown or duplicate episode")
        data[key] = timings(episode, *(records[key] for records in samples))
    require(set(data) == expected, "Missing episode")
    return data


if __name__ == "__main__":
    data = compute()
    print("LIBERO-10 task 0, seed 0, step-v1 | archived check | 3 pairs")
    for run in (1, 2, 3):
        left, right = (data[run, b][0] for b in STACKS)
        print(f"Run {run} gap (ms)   {left:,.2f} / {right:,.2f}   {left / right:.2f}x")
    print(f"{'Metric (ms unless specified)':<31} {'vLLM':>10} {'RUA':>10}  Speedup")
    for i, label in enumerate(LABELS):
        left, right = (mean(data[n, b][i] for n in (1, 2, 3)) for b in STACKS)
        print(f"{label:<31} {left:10,.2f} {right:10,.2f}  {left / right:.2f}x")
