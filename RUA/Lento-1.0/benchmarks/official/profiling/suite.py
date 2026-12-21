"""Pool native LIBERO-10 episodes by decision interval, never by episode means."""

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
import sys

if __package__:
    from .schema import STACKS, STAGES
    from .suite_report import render
    from .analyze import model_stats, save_table, stats
else:
    from schema import STACKS, STAGES
    from suite_report import render
    from analyze import model_stats, save_table, stats


def read(p):
    return json.loads(p.read_text())


def load_gaps(profile):
    with (profile / "gaps.csv").open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["turns"] = json.loads(row["turns"])
        for k, v in row.items():
            if k in ("previous", "following", "turns", "legacy"):
                continue
            row[k] = (
                None
                if not v
                else float(v)
                if k.startswith("stage_") or k.endswith("_ms")
                else int(v)
            )
    return rows


def select(rows):
    """Take five decision slots before testing capture coverage. Preserve missing slots."""
    seq = [g for g in rows if g["turns"]]
    for i in range(max(5, len(seq))):
        if i >= len(seq):
            yield dict(rank=i + 1, status="no_more_decisions", turns=[])
        else:
            row = seq[i]
            ok = row["replanning_ms"] is not None
            if ok:
                assert math.isclose(
                    sum(row[k] for k in STAGES), row["replanning_ms"], abs_tol=0.01
                )
            yield dict(
                row, rank=i + 1, status="included" if ok else "capture_or_boundary"
            )


def signature(e):
    lines = (e / "sources.txt").read_text().splitlines()
    cmd = read(e / "e2e_run_summary.json")["command"][:-1]
    assert cmd[-1] == "--output-dir"
    with (e / "events.jsonl").open() as f:
        params = next(x for x in map(json.loads, f) if x["name"] == "solve")
    d = {
        k: params[k]
        for k in (
            "budget",
            "layout",
            "max_tokens",
            "max_cells",
            "context",
            "evict",
            "observer",
        )
    }
    d["observer"].pop("model", None)
    return (
        tuple(s.split()[0] for s in lines[2:4]),
        tuple(cmd),
        hashlib.sha256(
            (e / "result/stateless/system_prompt.txt").read_bytes()
        ).hexdigest(),
        json.dumps(d, sort_keys=True),
    )


def load(root):
    manifest = read(root / "initial_states.json")
    states = {(x["task"], x["seed"]): x for x in manifest}
    if len(states) != len(manifest):
        raise ValueError("Duplicate task and seed in initial_states.json")
    assert set(states) == {(t, s) for t in range(10) for s in range(5)}
    episodes, intervals, calls, errors = [], [], {}, []
    signatures = {}
    for kind, stack in STACKS.items():
        for key, state in sorted(states.items()):
            t, s = key
            e = root / kind / f"t{t}-s{s}" / "evaluation"
            profile = e / "profile"
            result = e / "result/result.json"
            if not result.is_file() or not result.stat().st_size:
                continue
            if not all((profile / f).is_file() for f in ("summary.json", "spans.json")):
                errors.append(str(e.relative_to(root)))
                continue
            info = read(profile / "summary.json")
            o = info["outcome"]
            assert o["stack"] == stack and o["task"] == dict(
                suite="libero_10", task=t, seed=s
            )
            sig = signature(e)
            if key in signatures:
                assert signatures[key] == sig, (
                    kind,
                    key,
                    "different launcher, CLI, prompt or settings",
                )
            signatures[key] = sig
            token = (kind, t, s)
            labels = dict(
                runtime=kind,
                task=t,
                seed=s,
                eligible=o["eligible_for_aggregation"],
                valid=o["valid"],
                success=o["environment_success"],
                planner_error=o["planner_error"],
            )
            obs = info["observer"]
            spans = read(profile / "spans.json")
            waits = spans.get("observer_wait", [])
            gaps = load_gaps(profile) if info["actions"] >= 2 else []
            if len(gaps) != max(0, info["actions"] - 1):
                raise ValueError(f"Incomplete action intervals in {profile}")
            rows = list(select(gaps))
            assert [r["gap"] for r in rows[:5] if r["status"] == "included"] == info[
                "first5"
            ]["indices"]
            seen = set()
            for p in spans["planner"]:
                cid = token + (p["turn"],)
                assert cid not in calls
                calls[cid] = dict(labels, **p)
            for r in rows:
                for turn in r["turns"]:
                    assert turn not in seen and token + (turn,) in calls
                    seen.add(turn)
                intervals.append(dict(labels, **r))
            episodes.append(
                dict(
                    labels,
                    reset_id=state["reset_id"],
                    state_sha256=state["state_sha256"],
                    reason=o["termination_reason"],
                    turns=o["turns"],
                    steps=info["steps"],
                    actions=info["actions"],
                    elapsed_s=o["elapsed_s"],
                    cold_ms=info["cold_ms"],
                    waits=len(waits),
                    timeouts=sum(w.get("value") is False for w in waits),
                    observer=obs.get("completed"),
                    observer_errors=obs.get("errors"),
                    n=info["first5"]["replan"]["n"],
                    all_n=info["all_replans"]["replan"]["n"],
                    raw5_n=min(len(gaps), 5),
                    raw5_ms=[g["gap_ms"] for g in gaps[:5]],
                    **{
                        "engine_" + k: v
                        for k, v in info["engine"].items()
                        if isinstance(v, (int, float))
                    },
                )
            )
    return episodes, intervals, calls, errors


def group(rows, calls):
    selected = [r for r in rows if r["status"] == "included"]
    ps = [
        calls[(r["runtime"], r["task"], r["seed"], t)]
        for r in selected
        for t in r["turns"]
    ]
    return dict(
        counts=dict(Counter(r["status"] for r in rows)),
        interval=stats(r["replanning_ms"] for r in selected),
        stages={
            k: stats(r[k] for r in selected)
            for k in [*STAGES, "planner_ms", "capture_ms", "gap_ms"]
        },
        model=model_stats(ps),
        preview_rows=sum(p.get("preview_rows", 0) for p in ps),
        preview_reused=sum(p.get("preview_reused", 0) for p in ps),
        preview_ms=sum(p.get("preview_ms", 0) for p in ps),
    )


def aggregate(root):
    episodes, intervals, calls, errors = load(root)
    info = {}
    common = Counter(
        (r["task"], r["seed"], r["rank"])
        for r in intervals
        if r["status"] == "included" and r["rank"] <= 5
    )
    eligible = Counter(
        (r["task"], r["seed"], r["rank"])
        for r in intervals
        if r["status"] == "included" and r["rank"] <= 5 and r["eligible"]
    )
    for name in STACKS:
        es = [e for e in episodes if e["runtime"] == name]
        rows = [r for r in intervals if r["runtime"] == name]
        first = [r for r in rows if r["rank"] <= 5]
        for r in first:
            id_ = (r["task"], r["seed"], r["rank"])
            r["paired"] = common[id_] == 2
            r["paired_valid"] = eligible[id_] == 2
        info[name] = dict(
            episodes=len(es),
            valid=sum(e["valid"] for e in es),
            eligible=sum(e["eligible"] for e in es),
            success=sum(e["success"] is True for e in es),
            eligible_success=sum(e["eligible"] and e["success"] is True for e in es),
            turns=sum(e["turns"] for e in es),
            steps=sum(e["steps"] for e in es),
            waits=sum(e["waits"] for e in es),
            timeouts=sum(e["timeouts"] for e in es),
            cold=stats(e["cold_ms"] for e in es),
            elapsed=stats(e["elapsed_s"] for e in es),
            raw5=stats(x for e in es for x in e["raw5_ms"]),
            first5=group(first, calls),
            all_replans=group(
                [r for r in rows if r["status"] != "no_more_decisions"], calls
            ),
            paired=group([r for r in first if r["paired"]], calls),
            paired_valid=group([r for r in first if r["paired_valid"]], calls),
            valid5=group([r for r in first if r["eligible"]], calls),
            by_task=[
                dict(
                    episodes=sum(e["task"] == t for e in es),
                    success=sum(e["task"] == t and e["success"] is True for e in es),
                    **stats(
                        r["replanning_ms"]
                        for r in first
                        if r["task"] == t and r["status"] == "included"
                    ),
                )
                for t in range(10)
            ],
        )
    out = root / "profiles"
    out.mkdir(exist_ok=True)
    for filename, data in (
        ("episodes", episodes),
        ("intervals", intervals),
        ("planner", list(calls.values())),
    ):
        if data:
            tmp = out / (filename + ".tmp")
            save_table(tmp, data)
            tmp.replace(out / (filename + ".csv"))
        else:
            (out / (filename + ".csv")).unlink(missing_ok=True)
    info["missing_profiles"] = errors
    tmp = out / "summary.tmp"
    tmp.write_text(json.dumps(info, indent=2, ensure_ascii=False))
    tmp.replace(out / "summary.json")
    print(
        {k: (info[k]["episodes"], info[k]["first5"]["interval"]) for k in STACKS},
        errors,
        flush=True,
    )
    return info


if __name__ == "__main__":
    directory = Path(sys.argv[1]).resolve()
    render(directory, aggregate(directory))
