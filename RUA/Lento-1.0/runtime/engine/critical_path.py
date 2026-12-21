"""Inspect one episode's consecutive motion intervals on a common monotonic clock."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median


def overlap(a, b, c, d):
    return max(0, min(b, d) - max(a, c))


def device_overlap_ms(a, b):
    """Compare reset-to-last-token spans on one GPU, never with a host clock."""
    if not a or not b:
        return None
    if not all(
        x.get("device_begin_ns") and x.get("device_duration_ns") for x in (a, b)
    ):
        return None
    if a.get("clock_device") is None or a["clock_device"] != b.get("clock_device"):
        return None
    t, u = a["device_begin_ns"], b["device_begin_ns"]
    return overlap(t, t + a["device_duration_ns"], u, u + b["device_duration_ns"]) / 1e6


def observer_delays(post, samples, preview):
    """Separate time behind the same action's mid-check from other queueing."""
    mid = [
        x
        for x in samples
        if x["mode"] == "mid_act"
        and (x["cell"], x["act"]) == (post["cell"], post["act"])
    ]
    blocked = sum(
        overlap(post["ready"], post["start"], x["start"], x["end"]) for x in mid
    )
    result = dict(
        queue_mid=1000 * blocked,
        queue_other=1000 * max(0, post["start"] - post["ready"] - blocked),
    )
    gpu_post = device_overlap_ms(preview, post["stats"])
    if gpu_post is not None:
        result["gpu_preview_post"] = gpu_post
        gpu_mid = [device_overlap_ms(preview, x["stats"]) for x in mid]
        if None not in gpu_mid:
            result["gpu_preview_mid"] = sum(gpu_mid)
    return result


def intervals(trace):
    timeline = json.loads((trace / "timeline.json").read_text())
    turns = json.loads((trace / "turns.json").read_text())
    actions = timeline["actions"]
    for i, (left, right) in enumerate(zip(actions, actions[1:]), 1):
        start, end = left["end"], right["start"]
        decisions = [v for v in turns if start <= v["started"] < end]
        row = dict(
            gap=i,
            step=left["last"],
            next_action=right["name"],
            total=(end - start) * 1000,
            decisions=len(decisions),
        )
        if len(decisions) != 1:
            yield row
            continue
        t = decisions[0]
        s = t["stats"]
        suffix = s["launch_time"]
        post = [
            x
            for x in timeline["observer"]
            if x["mode"] == "post_act" and start <= x["start"] < end
        ]
        if len(post) != 1:
            yield row
            continue
        o = post[0]
        p = s.get("preview")
        before = (o["start"] - start) * 1000
        check = (o["end"] - o["start"]) * 1000
        after = (suffix - o["end"]) * 1000
        engine = s["wall_ms"]
        tail = (end - suffix) * 1000 - engine
        # Preview and PNG encoding fall within these intervals. Neither
        # duration is added to the five components of the elapsed time.
        assert (
            min(before, check, after, tail) >= 0
            and abs(before + check + after + engine + tail - row["total"]) < 1e-4
        )
        row.update(
            turn=t["turn"],
            before_post=before,
            post=check,
            post_to_suffix=after,
            suffix_engine=engine,
            after_engine=tail,
            suffix_prefill=s["language_ms"],
            decode=s["last_ms"] - s["first_ms"],
            preview_prefill=p["language_ms"] if p else 0,
            preview_overlap=(
                max(0, min(o["end"], p["end"]) - max(o["start"], p["launch"])) * 1000
                if p
                else 0
            ),
            reused=p["reused"] if p else 0,
            cache=s["cached_input_tokens"],
            graph_rows=s["graph_rows"] + (p["rows"] if p else 0),
        )
        if "received" in o:
            row.update(
                **observer_delays(o, timeline["observer"], p),
                feedback_until_infer=(o["received"] - start) * 1000,
                image_prep=(o["ready"] - o["received"]) * 1000,
                queue=(o["start"] - o["ready"]) * 1000,
            )
        yield row


def summarize(trace):
    rows = list(intervals(trace))
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (trace.parent / "critical_path.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in rows:
            w.writerow(
                {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}
            )
    valid = [row for row in rows if "post" in row]
    print(
        trace,
        len(valid),
        "decomposed /",
        sum(x["decisions"] > 0 for x in rows),
        "with decisions",
    )
    for fn in (mean, median):
        print(
            fn.__name__,
            {
                k: round(fn(x[k] for x in valid if k in x), 2)
                for k in keys
                if any(k in x for x in valid)
                and k not in {"gap", "step", "next_action", "decisions", "turn"}
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    summarize(parser.parse_args().trace)
