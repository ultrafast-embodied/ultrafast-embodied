"""Check task success, launch integrity, graph ownership and per-call accounting."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(folder):
    h = hashlib.sha256()
    for src in sorted(folder.rglob("*")):
        if not src.is_file() or src.suffix not in {
            ".py",
            ".cu",
            ".cuh",
            ".cpp",
            ".h",
            ".hpp",
        }:
            continue
        rel = src.relative_to(folder).as_posix()
        h.update(rel.encode() + b"\0")
        h.update(hashlib.sha256(src.read_bytes()).digest())
    return h.hexdigest()


def csv_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def close(a, b):
    assert math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-6), (a, b)


def from_events(folder, task, seed):
    summary = read(folder / "summary.json")
    checked = read(folder / "checked.json")
    assert checked == summary["outcome"]
    assert checked["stack"] == "lento-integrated"
    assert checked["task"] == {"suite": "libero_10", "task": task, "seed": seed}
    first = summary["first5"]
    gaps = [q for q in csv_rows(folder / "gaps.csv") if int(q["planner_calls"])][:5]
    valid = [q for q in gaps if q["replanning_ms"] not in {"", "None"}]
    assert first["indices"] == [int(q["gap"]) for q in valid]
    turns = {i for q in valid for i in json.loads(q["turns"])}
    assert 1 not in turns
    planner = csv_rows(folder / "planner.csv")
    calls = [
        json.loads(s)
        for s in (folder / "requests.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    calls = [c for c in calls if c["role"] == "planner"]
    close(summary["cold_ms"], float(planner[0]["ms"]))
    assert len(calls) == len(planner)
    durations = []
    rounds = 0
    accepted = 0
    for row, event in zip(planner, calls):
        for field in ["n", "k", "cached", "accepted", "proposed", "graph_rows"]:
            assert int(row[field]) == event[field]
        close(float(row["prefill_ms"]), event["first_ms"])
        value = event["last_ms"] - event["first_ms"]
        close(float(row["decode_ms"]), value)
        if int(row["turn"]) in turns:
            assert event["proposed"] % 7 == 0
            durations.append(value)
            rounds += event["proposed"] // 7
            accepted += event["accepted"]
    model = first["model"]
    assert len(durations) == model["requests"] == model["matched"]
    assert rounds == model["drafts"] and accepted == model["accepted"]
    if durations:
        close(mean(durations), model["decode_ms"]["mean"])
    eligible = (
        checked["eligible_for_aggregation"]
        and len(valid) == 5
        and model["requests"] == model["spec_matched"] > 0
    )
    return eligible, durations, rounds


class Profile:
    """Give the existing verifier its flat view without copying or rewriting records."""

    def __init__(self, run):
        self.run = run

    def __truediv__(self, key):
        if key == "requests.jsonl":
            return self.run / key
        if key == "checked.json":
            return self.run / "evaluation" / key
        return self.run / "evaluation/profile" / key


def verify_run(run, task, seed):
    profile = Profile(run)
    cfg = read(run / "planner_config.json")
    source = ROOT / "8x-A800-80GB/kernels/decode/source"
    h = digest(source)
    assert cfg["sha"] == h and cfg["library"] == sha(Path(cfg["plugin"]))
    assert cfg["label"] == "x07"
    assert Path(cfg["source"]) == source
    assert (
        Path(cfg["plugin"]).resolve()
        == (ROOT / ".vla/current/decode/decode.so").resolve()
    )
    assert read(run / "build.json")["libraries"]["decode/decode.so"] == cfg["library"]
    graphs = read(run / "width8.json")
    assert Path(graphs["plugin"]) == Path(cfg["plugin"])
    assert graphs["process"] == int((run / "server.pid").read_text())
    assert graphs["width"] == 8 and graphs["phase"] == "production"
    assert not graphs["schedulers"] and len(graphs["ranks"]) == 8
    for role in ("planner", "observer"):
        order = read(run / (role + "_order.json"))
        assert len(order) == 8
        for rank, record in enumerate(order):
            assert record["rank"] == rank and record["registered"]
            names = record["names"]
            assert sum("boundary4rms8" in n for n in names) == 1
            assert sum("vocab84join" in n for n in names) == 1
            start = next(i for i, n in enumerate(names) if "boundary4rms8" in n)
            end = next(i for i, n in enumerate(names) if "vocab84join" in n)
            assert start < end
            if role == "planner":
                captured = graphs["ranks"][rank]
                assert captured["registered"] and captured["rank"] == rank
                assert (
                    Counter(n for n in names if n not in {"MEMSET", "MEMCPY"})
                    == captured["names"]
                )
        print(role, "x07 verified on all 8 ranks")
    log = (run / "server.log").read_text()
    captures = re.findall(r"^A800 prefill \('(\w+)', (\d+)(, 4)?\)", log, re.M)
    types = Counter(k for k, _, _ in captures)
    assert types["turn"] and types["rolling"] and "A800 ready" in log, types
    print("A800 prefill captures", dict(types), "Molmo ready")
    events = [
        json.loads(line) for line in (run / "requests.jsonl").read_text().splitlines()
    ]
    for role, kind in [("planner", "rolling"), ("observer", "turn")]:
        buckets = {
            int(n)
            for k, n, views in captures
            if k == kind and (kind != "turn" or views)
        }
        calls = [event for event in events if event["role"] == role]
        hits = sum(event["graph_rows"] in buckets for event in calls)
        assert hits > 0 and any(event["proposed"] for event in calls), role
        print(role, "requests matching an A800 prefill graph", hits, "/", len(calls))
    assert read(run / "shutdown.json")["ok"]
    checked = read(profile / "checked.json")
    eligible, durations, rounds = from_events(profile, task, seed)
    stop = checked["stop_info"]
    assert checked["success"] and checked["environment_success"], checked[
        "termination_reason"
    ]
    assert (
        checked["valid"]
        and checked["eligible_for_aggregation"]
        and not checked["planner_error"]
    )
    assert stop["execution_certain"] and not stop["process_interrupted"]
    assert stop["result_delivery_complete"] and stop["cleanup_complete"]
    stats = read(profile / "summary.json")["first5"]
    print(
        f"LIBERO-10 task={task} seed={seed} valid success, {checked['turns']} turns, {checked['elapsed_s']:.2f} s"
    )
    if eligible:
        print(
            "first5", stats["indices"], "calls", len(durations), "draft rounds", rounds
        )
        for key in ("prefill_ms", "decode_ms", "ms"):
            print(key, stats["model"][key]["mean"])
        print("replan_ms", stats["replan"]["mean"])
    else:
        print("No complete first5 timing. Task result retained, timing excluded.")
        if (task, seed) == (0, 0):
            raise ValueError(
                "Task 0 seed 0 requires full first5 for release validation"
            )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("task", type=int)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    verify_run(args.run.resolve(strict=True), args.task, args.seed)
