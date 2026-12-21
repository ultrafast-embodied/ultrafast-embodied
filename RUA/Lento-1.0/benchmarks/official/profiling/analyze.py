"""Offline analysis of one native RUAInfer/RPent episode. No inference imports."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
import csv
import json
import math
import sys

if __package__:
    from .outcome import check
else:
    from outcome import check


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def stats(seq):
    vals = list(seq)
    return dict(n=len(vals), mean=mean(vals), p50=median(vals)) if vals else dict(n=0)


def save_table(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        writer.writeheader()
        writer.writerows(rows)


def intervals(events, *, unfinished=None):
    pending = defaultdict(list)
    spans = defaultdict(list)
    for x in sorted(events, key=lambda r: r["t"]):
        key = (x["name"], x["tid"])
        if x["ev"] == "start":
            pending[key].append(x)
            continue
        start = pending[key].pop()
        extra = {
            k: v for k, v in (start | x).items() if k not in ("name", "tid", "ev", "t")
        }
        spans[x["name"]].append(
            dict(start=start["t"], end=x["t"], ms=(x["t"] - start["t"]) * 1000, **extra)
        )
    for group in spans.values():
        group.sort(key=lambda s: s["start"])
    if unfinished is not None:
        unfinished.extend(event for seq in pending.values() for event in seq)
    incomplete = Counter(name for (name, _), seq in pending.items() for _ in seq)
    return spans, dict(incomplete)


def bind_vllm(folder, calls, observers=()):
    samples = records(folder / "counters.jsonl")
    deltas = []
    last_finish = 0
    for i, (a, b) in enumerate(zip(samples, samples[1:]), 1):
        diff = {k: v - a["counters"].get(k, 0) for k, v in b["counters"].items()}
        if diff.get("request_inference_time_seconds_count") == 1:
            deltas.append(
                dict(
                    t=b["t"],
                    begin=last_finish,
                    finish=i,
                    n=diff["request_prompt_tokens_sum"],
                    k=diff["request_generation_tokens_sum"],
                    computed=diff["request_prefill_kv_computed_tokens_sum"],
                    prefill_ms=diff["request_prefill_time_seconds_sum"] * 1000,
                    decode_ms=diff["request_decode_time_seconds_sum"] * 1000,
                )
            )
        if diff.get("request_inference_time_seconds_count", 0) > 0:
            last_finish = i
    for p in calls:
        # Usage records in stock vLLM do not populate cached_tokens. Use only
        # isolated deltas with the same prompt and completion lengths.
        p.pop("cached", None)
        found = [
            d
            for d in deltas
            if p["start"] <= d["t"] <= p["end"] + 0.3
            and (p["n"], p["k"]) == (d["n"], d["k"])
        ]
        if len(found) == 1:
            d = found[0]
            deltas.remove(d)
            p.update(
                prefill_ms=d["prefill_ms"],
                decode_ms=d["decode_ms"],
                cached=int(p["n"] - d["computed"]),
            )
            # Draft counters update during generation. Exclude overlapping
            # requests and require the independent output count to reconcile.
            lo, hi = d["begin"], d["finish"]
            if samples[lo + 1]["t"] >= p["start"] and not any(
                obs["start"] < d["t"] and obs["end"] > p["start"] for obs in observers
            ):

                def spec(key):
                    name = f"spec_decode_num_{key}_total"
                    return int(
                        samples[hi]["counters"].get(name, 0)
                        - samples[lo]["counters"].get(name, 0)
                    )

                drafts, accepted, proposed = (
                    spec("drafts"),
                    spec("accepted_tokens"),
                    spec("draft_tokens"),
                )
                if drafts and proposed == drafts * 7 and accepted + drafts == p["k"]:
                    p.update(drafts=drafts, accepted=accepted, proposed=proposed)
    first, last = samples[0]["counters"], samples[-1]["counters"]
    diff = {k: v - first.get(k, 0) for k, v in last.items()}
    n = diff["request_prompt_tokens_sum"]
    total = diff["request_inference_time_seconds_count"]
    cached = n - diff["request_prefill_kv_computed_tokens_sum"]
    if (folder / "metrics.end").is_file():
        endpoint = {}
        for name, sign in (("metrics.end", 1), ("metrics.begin", -1)):
            if not (folder / name).is_file():
                continue
            for line in (folder / name).read_text().splitlines():
                if line.startswith("vllm:"):
                    key = line.split("{", 1)[0]
                    endpoint[key] = endpoint.get(key, 0) + sign * float(
                        line.split()[-1]
                    )
        for key, v in [
            ("prefix_cache_hits_total", cached),
            ("prefix_cache_queries_total", n),
            ("request_inference_time_seconds_count", total),
        ]:
            assert endpoint["vllm:" + key] == v, (key, v)
    return dict(
        requests=total,
        input=n,
        cached=cached,
        prefix_pct=100 * cached / n if n else None,
    )


def bind_ultrafast(folder, calls):
    rows = records(folder.parent / "requests.jsonl")
    planners = [r for r in rows if r["role"] == "planner"]
    for p, d in zip(calls, planners, strict=True):
        assert p["start"] <= d["start"] <= p["end"]
        assert all(p[k] == d[k] for k in ["n", "k", "cached"])
        p.update(
            prefill_ms=d["first_ms"],
            decode_ms=d["last_ms"] - d["first_ms"],
            resident=d["resident"],
            drafts=d["proposed"] // 7,
            accepted=d["accepted"],
            proposed=d["proposed"],
            graph_rows=d["graph_rows"],
        )
        if "preview" in d:
            preview = d["preview"] or {}
            p.update(
                preview_ms=preview.get("first_ms", 0),
                preview_rows=preview.get("rows", 0),
                preview_reused=preview.get("reused", 0),
                preview_unchanged=preview.get("unchanged"),
            )
            assert 0 <= p["preview_reused"] <= p["preview_rows"]
            assert p["preview_reused"] + p["cached"] <= p["n"]
    q = [r for r in rows if r["role"] in ("planner", "observer")]
    n = sum(r["n"] for r in q)
    cached = sum(r.get("cached", 0) for r in q)
    return dict(
        requests=len(q),
        input=n,
        cached=cached,
        prefix_pct=100 * cached / n if n else None,
    )


def model_stats(calls):
    matched = [p for p in calls if "prefill_ms" in p]
    n = sum(p["n"] for p in matched)
    cached = sum(p["cached"] for p in matched)
    d = sum(p["decode_ms"] for p in matched)
    verified = [
        p
        for p in matched
        if p.get("drafts", 0) > 0 and p["drafts"] * 7 == p["proposed"]
    ]
    drafts = sum(p["drafts"] for p in verified)
    accepted = sum(p["accepted"] for p in verified)
    return dict(
        requests=len(calls),
        matched=len(matched),
        spec_matched=len(verified),
        drafts=drafts,
        accepted=accepted,
        acceptance_length=1 + accepted / drafts if drafts else None,
        input_tokens=n,
        cached_tokens=cached,
        prefix_pct=100 * cached / n if n else None,
        decode_tps=1000 * sum(p["k"] - 1 for p in matched) / d if d else None,
        **{
            k: stats(p[k] for p in matched)
            for k in ("n", "k", "computed", "prefill_ms", "decode_ms", "other_ms", "ms")
        },
    )


def motions(spans):
    acts = []
    for a in spans["act"]:
        steps = [
            s
            for s in spans["step"]
            if a["start"] <= s["start"] and s["end"] <= a["end"]
        ]
        if steps:
            acts.append(
                dict(
                    tool=a["tool"],
                    start=steps[0]["start"],
                    end=steps[-1]["end"],
                    steps=len(steps),
                )
            )
    assert sum(a["steps"] for a in acts) == len(spans["step"]), (
        "Unattributed simulator calls"
    )
    return acts


# Split the wall clock into non-overlapping slices. Observer requests run
# concurrently. Only the synchronous wait on the RPent thread is charged.
PRIORITY = (
    "capture",
    "map",
    "observer_wait",
    "history",
    "planner",
    "ground",
    "localize",
    "encode",
    "code",
    "misc",
)


def split_gap(left, right, spans):
    lo, hi = left["end"], right["start"]
    assert hi >= lo
    clipped = []
    times = {lo, hi}
    for name in PRIORITY[:-1]:
        for s in spans[name]:
            a, b = max(s["start"], lo), min(s["end"], hi)
            if b > a:
                times.update([a, b])
                clipped.append((name, a, b))
    by_stage = dict.fromkeys(PRIORITY, 0.0)
    times = sorted(times)
    for a, b in zip(times, times[1:]):
        key = next((key for key, s, e in clipped if s <= a and b <= e), "misc")
        by_stage[key] += (b - a) * 1000

    def inside(name):
        return [r for r in spans[name] if lo <= r["start"] < hi]

    calls = inside("planner")
    maps = inside("map")
    caps = inside("capture")
    capture = sum(c["capture_ms"] for c in caps)
    raw = (hi - lo) * 1000
    actual = by_stage.pop("capture")
    by_stage["misc"] += actual - capture
    by_stage["vision"] = sum(m["timing"]["frontend_s"] * 1000 for m in maps)
    by_stage["map"] -= by_stage["vision"]
    row = dict(
        previous=left["tool"],
        following=right["tool"],
        gap_ms=raw,
        turns=[p["turn"] for p in calls],
        planner_calls=len(calls),
        capture_ms=capture,
        captures=len(caps),
        maps=len(maps),
        replanning_ms=None,
        legacy=False,
        planner_ms=by_stage["planner"],
        ground_calls=len(inside("ground")),
    )
    if (
        calls
        and len(caps) == 1
        and 0 < capture < raw
        and caps[0]["end"] <= calls[0]["start"]
        and calls[-1]["end"] <= hi
    ):
        row.update(
            replanning_ms=raw - capture,
            legacy=len(maps) == 1 and maps[0]["end"] <= calls[0]["start"],
        )
    if calls:
        row["before_ms"] = (calls[0]["start"] - lo) * 1000 - capture
        row["after_ms"] = (hi - calls[-1]["end"]) * 1000
    for key in ("prefill", "decode", "other", "unmatched"):
        by_stage[key] = 0.0
    assert math.isclose(
        by_stage.pop("planner"), sum(p["ms"] for p in calls), abs_tol=0.01
    )
    for p in calls:
        if "prefill_ms" in p:
            for key in ("prefill", "decode", "other"):
                by_stage[key] += p[key + "_ms"]
        else:
            by_stage["unmatched"] += p["ms"]
    assert math.isclose(sum(by_stage.values()), raw - capture, abs_tol=0.01)
    row.update({"stage_" + key: v for key, v in by_stage.items()})
    return row


def cancelled_mid_checks(folder, spans, unfinished, completed):
    """Only accept a missing PY_RETURN for a proven pre-dispatch cancellation."""
    if not unfinished:
        return []
    # _check_motion_before_dispatch raises _MotionEnded. The caller records
    # a stale verdict, but the method never returns and has no HTTP duration.
    cancelled = [
        v for v in records(folder / "result/stateless/async_observer.jsonl")
        if v["status"] == "stale" and not v["raw_response"]
        and v["summary"] == "Motion ended before mid-ACT inference"
    ]
    assert len(cancelled) == len(unfinished)
    assert len(spans["observer"]) + len(cancelled) == completed
    served = [
        r for r in records(folder.parent / "requests.jsonl") if r["role"] == "observer"
    ]
    assert len(served) == len(spans["observer"])
    for event in unfinished:
        assert event["name"] == "observer" and event["mode"] == "mid_act"
        # Older traces only carry the thread and mode. Recover the action
        # key from its enclosing tool span and matching end_motion callback.
        t = event["t"]
        act, = [a for a in spans["act"] if a["start"] <= t <= a["end"]]
        closing, = [
            m for m in spans["end_motion"]
            if act["start"] <= m["start"] and m["end"] <= act["end"] and m["value"]
        ]
        verdict, = [
            v for v in cancelled
            if [v["cell_index"], v["act_index"]] == closing["value"]
            and event.get("request_id", v["request_id"]) == v["request_id"]
        ]
        assert not any(t <= r["start"] < act["end"] for r in served)
        cancelled.remove(verdict)
    return [event["t"] for event in unfinished]


def analyze(folder):
    folder = Path(folder).resolve()
    if (folder / "checked.json").exists():
        checked = json.loads((folder / "checked.json").read_text())
    else:
        # A native failure still has timing information, never mark it valid.
        checked = check(folder, diagnostic=True)
    report = json.loads((folder / "result/stateless/report.json").read_text())
    unfinished = []
    spans, incomplete = intervals(records(folder / "events.jsonl"), unfinished=unfinished)
    cancelled = []
    if incomplete and checked["stack"] == "lento-integrated":
        cancelled = cancelled_mid_checks(
            folder, spans, unfinished, report["async_observer"]["completed"]
        )
    assert len(spans["solve"]) == 1 and len(unfinished) == len(cancelled), incomplete
    calls = spans["planner"]
    assert all(p["requests"] == 1 for p in calls)
    assert len(calls) == report["requests"]
    assert (sum(p["n"] for p in calls), sum(p["k"] for p in calls)) == (
        report["tokens"]["input"],
        report["tokens"]["output"],
    )
    engine = (
        bind_vllm(folder, calls, spans["observer"])
        if checked["stack"] == "lento"
        else bind_ultrafast(folder, calls)
    )
    for p in calls:
        if "cached" in p:
            p["computed"] = p["n"] - p["cached"]
            p["other_ms"] = p["ms"] - p["prefill_ms"] - p["decode_ms"]
            assert 0 <= p["cached"] <= p["n"] and p["other_ms"] >= -0.01
    acts = motions(spans)
    gaps = [
        dict(gap=i, **split_gap(left, right, spans))
        for i, (left, right) in enumerate(zip(acts, acts[1:]), 1)
    ]
    motion = sum(a["end"] - a["start"] for a in acts)
    if acts:
        assert math.isclose(
            sum(g["gap_ms"] for g in gaps) / 1000 + motion,
            acts[-1]["end"] - acts[0]["start"],
            abs_tol=1e-5,
        )
    replans = [g for g in gaps if g["turns"]]

    def group(seq):
        valid = [g for g in seq if g["replanning_ms"] is not None]
        ids = {t for g in valid for t in g["turns"]}
        return dict(
            indices=[g["gap"] for g in valid],
            raw=stats(g["gap_ms"] for g in seq),
            replan=stats(g["replanning_ms"] for g in valid),
            model=model_stats([p for p in calls if p["turn"] in ids]),
            breakdown={
                key: stats(g[key] for g in valid)
                for key in valid[0]
                if key.startswith("stage_")
                or key in ("planner_ms", "capture_ms", "before_ms", "after_ms")
            }
            if valid
            else {},
        )

    data = dict(
        outcome=checked,
        actions=len(acts),
        steps=len(spans["step"]),
        motion_s=motion,
        engine=engine,
        first5=group(replans[:5]),
        all_replans=group(replans),
        legacy5=group([g for g in replans[:5] if g["legacy"]]),
        raw5=stats(g["gap_ms"] for g in gaps[:5]),
        raw_all=stats(g["gap_ms"] for g in gaps),
        direct=stats(g["gap_ms"] for g in gaps if not g["turns"]),
        models=model_stats(calls),
        cold_ms=calls[0]["ms"],
        evict=dict(Counter(str(s["value"]) for s in spans["evict"])),
        observer=report["async_observer"],
        cancelled_before_dispatch=cancelled,
        stages={k: stats(s["ms"] for s in spans[k]) for k in spans},
        budgets=dict(Counter(s["value"] for s in spans["budget"])),
    )
    out = folder / "profile"
    out.mkdir(exist_ok=True)
    for name, rows in [("gaps", gaps), ("planner", calls), ("motions", acts)]:
        save_table(out / (name + ".csv"), rows)
    for name, obj in [("summary", data), ("spans", spans)]:
        (out / (name + ".json")).write_text(json.dumps(obj, indent=2) + "\n")
    print(
        checked["stack"],
        checked["valid"],
        data["first5"]["replan"],
        data["models"]["matched"],
        "of",
        len(calls),
    )
    return data


if __name__ == "__main__":
    analyze(sys.argv[1])
