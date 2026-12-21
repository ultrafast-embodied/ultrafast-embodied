"""Replay fixed RPent Post-Act, preview and Planner requests on the TP8 service.

The measured span covers Observer service start to Planner completion. No
simulation, tool execution or HTTP client is included. See tools/official/README.md.
"""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from statistics import mean, median

from chat import unpack
from critical_path import device_overlap_ms
from rolling import BLOCK, BUCKET, CHUNK, torch

clock = time.perf_counter


class Recorder:
    """Opt-in diagnostic for one episode. Keep images off disk during timing."""

    def __init__(self, path):
        self.path = path
        self.rows = []
        self.turn = 0

    def chat(self, start, body):
        if self.turn >= 6:
            return
        if body.get("tools"):
            self.turn += 1
            self.rows.append((start, "planner", self.turn, body))
        elif any(
            part.get("text", "").startswith("POST-ACT CURRENT (")
            for msg in body.get("messages", [])
            if isinstance(msg.get("content"), list)
            for part in msg["content"]
        ):
            self.rows.append((start, "post", self.turn + 1, body))

    def preview(self, start, meta):
        if meta["turn"] <= 6:
            self.rows.append((start, "preview", meta["turn"], meta))

    def save(self):
        fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "w") as stream:
            json.dump(self.rows, stream, ensure_ascii=False)


def group_requests(records):
    """A cell can issue several tools. Match only its last Post-Act check."""
    turns = {}
    for timestamp, kind, turn, body in sorted(records, key=lambda row: row[0]):
        group = turns.setdefault(turn, {})
        if kind in group and kind != "post":
            raise ValueError(f"Duplicate {kind} for turn {turn}")
        group[kind] = (timestamp, body)
    for turn in range(1, 7):
        group = turns[turn]
        if turn == 1:
            continue
        start = group["post"][0]
        delta = group["preview"][0] - start
        if not (0 <= delta < 0.6 and group["planner"][0] > start):
            raise ValueError(f"Unexpected Observer/preview order at turn {turn}")
        if group["preview"][1]["turn"] != turn:
            raise ValueError(f"Incorrect candidate for turn {turn}")
    return turns


def layouts(cap):
    if cap < BUCKET or cap > CHUNK or cap % BLOCK:
        raise ValueError("Preview cap must be a multiple of 256 in [1024, 4096]")
    return tuple(range(cap - BUCKET + BLOCK, cap + 1, BLOCK))


def generated(model, n):
    return model.ranks[0].cpu[32 : 32 + n].tolist()


def service_calls(records, requests):
    """Bind by host timestamps at the entrance to Runtime.chat."""
    calls = {}
    for turn in range(2, 7):
        t = records[turn]["post"][0]
        matches = [
            x for x in requests if x["role"] == "observer" and abs(x["start"] - t) < .01
        ]
        if len(matches) != 1:
            raise ValueError(f"Cannot bind Post-Act at turn {turn}")
        calls[turn] = matches[0]
    return calls


@torch.inference_mode()
def prime_observer(obs, body, count):
    # Recreate the source rollout's cache hit count before the timed window.
    # The trace records hit counts, not image identities. This replay uses
    # trailing frames to reproduce the count, including for older traces.
    views = unpack(body)[1]
    if len(views) != 4 or not 0 <= count <= 4:
        raise ValueError("Expected four RPent Observer frames")
    with obs.lock, obs.encoder.rank.active():
        obs.encoder.cache.clear()
        if count:
            obs.encoder.gather(views[-count:], None)
        obs.encoder.rank.stream.synchronize()


@torch.inference_mode()
def observe(obs, body):
    start = clock()
    messages, views, _, limit = unpack(body)
    with obs.lock:
        _, n, k = obs.chat(messages, views, limit=limit, window=8192)
        end = clock()
        return dict(
            start=start, end=end, n=n, ids=generated(obs, k), stats=dict(obs.stats)
        )


def prepare_turns(groups):
    # Freeze both cameras and make them resident as in integrated LIBERO.
    import numpy as np

    inputs = {}
    for turn in range(1, 7):
        msgs, views, tools, limit = unpack(groups[turn]["planner"][1])
        frames = torch.from_numpy(np.stack([np.asarray(im) for im in views])).to(7)
        inputs[turn] = (msgs, frames.unbind(), tools, limit)
    torch.cuda.synchronize(7)
    return inputs


def planner(rolling, inputs):
    msgs, pics, tools, limit = inputs
    _, n, k, stats = rolling.chat(msgs, pics, tools, limit=limit)
    return n, k, stats


def replay_turn(rt, worker, group, inputs, source, cap):
    obs, rolling = rt.observer, rt.rolling
    post_t, post = group["post"]
    pre_t, candidate = group["preview"]
    prime_observer(obs, post, source["encoder_hits"])
    scheduled = clock() + (pre_t - post_t)
    future = worker.submit(observe, obs, post)
    if cap:
        time.sleep(max(0, scheduled - clock()))
        rolling.preview_text(candidate["messages"], candidate["tools"])
        if rolling.preview is None:
            raise RuntimeError("Preview was not executed")
    result = future.result()
    if result["n"] != source["n"] or result["stats"]["encoder_hits"] != source["encoder_hits"]:
        raise RuntimeError("Replay input length or visual cache state changed")
    # Join both branches before the formal call. The client timeout is not
    # simulated; a timeout could otherwise change the authoritative prompt.
    ready = clock()
    n, k, stats = planner(rolling, inputs)
    end = clock()
    preview = stats["preview"]
    o = result["stats"]
    if stats["captured"] or (preview and preview["rows"] != preview["reused"]):
        raise RuntimeError("Unexpected graph capture or partial candidate reuse")
    return dict(
        turn=candidate["turn"], cap=cap,
        observer_n=result["n"], observer_ids=result["ids"], planner_n=n,
        planner_ids=generated(rt.model, k), encoder_hits=o["encoder_hits"],
        observer_ms=(result["end"] - result["start"]) * 1000,
        observer_prefill_ms=o["first_ms"],
        observer_decode_ms=o["last_ms"] - o["first_ms"],
        preview_rows=preview["rows"] if preview else 0,
        preview_ms=preview["first_ms"] if preview else 0,
        preview_offset_ms=(preview["begin"] - result["start"]) * 1000 if preview else None,
        overlap_ms=device_overlap_ms(o, preview) if preview else 0,
        tail_ms=max(0, preview["end"] - result["end"]) * 1000 if preview else 0,
        cached=stats["cached_input_tokens"], suffix_rows=stats["graph_rows"],
        planner_prefill_ms=stats["first_ms"],
        join_ms=(ready - result["start"]) * 1000,
        planner_ms=(end - ready) * 1000, total_ms=(end - result["start"]) * 1000,
    )


def summary(rows):
    ref = {r["turn"]: r for r in rows if r["cap"] == CHUNK}
    if len(ref) != 5:
        raise ValueError("Include the 4096 baseline")
    for cap in sorted({r["cap"] for r in rows}):
        group = [r for r in rows if r["cap"] == cap]
        print("cap", cap, "n", len(group))
        for field in ("cached", "observer_n", "planner_n", "observer_ids", "planner_ids"):
            same = sum(r[field] == ref[r["turn"]][field] for r in group)
            print(field, same, "/", len(group))
        for key in ("observer_ms", "observer_prefill_ms", "observer_decode_ms",
                    "overlap_ms", "tail_ms", "join_ms", "planner_prefill_ms",
                    "planner_ms", "total_ms"):
            vals = [r[key] for r in group]
            print(key, round(mean(vals), 2), round(median(vals), 2))


@torch.inference_mode()
def benchmark(rt, records, requests, output, caps, repeats):
    if repeats < 1 or CHUNK not in caps:
        raise ValueError("Use at least one round and include the default Preview cap")
    groups = group_requests(records)
    calls = service_calls(groups, requests)
    inputs = prepare_turns(groups)
    rolling = rt.rolling
    original = rolling.chunks
    rows = []
    try:
        rolling.reset()
        rolling.chunks = tuple(sorted({v for cap in caps if cap for v in layouts(cap)}))
        rolling.warm_chunk()
        with output.open("x", buffering=1) as stream, ThreadPoolExecutor(max_workers=1) as worker:
            for repeat in range(repeats):
                # Rotate policy order to distribute startup and clock effects.
                start = repeat % len(caps)
                for cap in caps[start:] + caps[:start]:
                    rolling.reset()
                    rolling.chunks = layouts(cap) if cap else original
                    planner(rolling, inputs[1])
                    for turn in range(2, 7):
                        row = replay_turn(rt, worker, groups[turn], inputs[turn], calls[turn], cap)
                        row["repeat"] = repeat
                        rows.append(row)
                        stream.write(json.dumps(row) + "\n")
    finally:
        rolling.reset()
        rolling.chunks = original
    summary(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="Directory with fixed.json and requests.jsonl")
    parser.add_argument("output", type=Path)
    parser.add_argument("--caps", nargs="+", type=int, default=[4096, 0, 3072])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    os.environ["LENTO_INTEGRATED"] = "1"
    os.environ.pop("LENTO_RECORD_PREVIEW", None)
    if "WORK" not in os.environ:
        parser.error("Source tools/loop/env.sh and set WORK to an empty directory")
    work = Path(os.environ["WORK"])
    work.mkdir(parents=True, exist_ok=True)
    if (work / "requests.jsonl").exists():
        parser.error("Set WORK to a fresh directory before replay")
    from server import Runtime

    with ExitStack() as stack:
        benchmark(
            Runtime(stack), json.loads((args.trace / "fixed.json").read_text()),
            [json.loads(line) for line in (args.trace / "requests.jsonl").read_text().splitlines()],
            args.output, args.caps, args.repeats,
        )
