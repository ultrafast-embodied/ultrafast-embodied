"""Run each native backend in an isolated process and pool samples across frames."""

import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

from prepare import GPU, HERE, runtime


def summarize(work, cfg, method):
    tasks = cfg["tasks"]
    errors = {}
    latencies = {"cpu": [], "model": []}
    episodes = []
    clocks = set()
    for task in tasks:
        name = f"t{task:02}.json"
        probe = json.loads((work / "probes" / method / name).read_text())
        expected = {f"t{task:02}_i07_q{q:02}.npz" for q in (0, 8)}
        if set(probe["checks"]) != expected:
            raise ValueError("Incomplete actions")
        for frame, row in probe["checks"].items():
            if row["exceeded"]:
                errors[frame] = row["errors"]
        if cfg["rounds"]:
            speed = json.loads((work / "reports/suite-speed" / method / name).read_text())
            if set(speed["fixtures"]) != expected or speed["seeds"] != [80504 + task * 2, 80505 + task * 2]:
                raise ValueError("Unexpected observations or noise seeds")
            clocks.update(int(c.split(",")[0]) for c in speed["clocks"])
            for key in latencies:
                rows = speed["samples_ms"][key]
                if len(rows) != 2 or any(len(row) != cfg["rounds"] for row in rows):
                    raise ValueError("Missing timing samples")
                latencies[key].extend(value for row in rows for value in row)
        if cfg["episodes"]:
            rows = json.loads((work / "reports/episodes" / method / name).read_text())["episodes"]
            if len(rows) != cfg["episodes"]:
                raise ValueError("Incomplete rollouts")
            for i, row in enumerate(rows):
                if (
                    row["task"] != task
                    or row["initial"] != i
                    or row["seed"] != 2601 + 100 * task + i
                    or not 1 <= row["steps"] <= 720
                    or type(row["success"]) is not bool
                ):
                    raise ValueError("Invalid rollout")
            episodes.extend(rows)
    result = dict(
        frames=2 * len(tasks),
        actions_within_limits=not errors,
        action_failures=errors,
        sampled_graphics_mhz=sorted(clocks),
        full_suite=len(episodes) == 500,
        calls_per_scope=len(latencies["cpu"]),
        episodes=len(episodes),
        successes=sum(e["success"] for e in episodes),
    )
    if cfg["rounds"]:
        if not clocks or (cfg["clocks"] != "observe" and clocks != {2520}):
            raise ValueError("Missing or unexpected GPU clock readings")
        result.update(
            e2e_p50_ms=statistics.median(latencies["cpu"]), model_p50_ms=statistics.median(latencies["model"])
        )
    return result


def main(work):
    sys.path.insert(0, str(GPU / "tests"))
    from bench import clock_policy

    cfg = json.loads((work / "settings.json").read_text())
    methods = cfg["methods"]
    py = [sys.executable, "-B"]
    cache = work.parent
    if cfg["clocks"] != "observe":
        os.environ["REQUIRE_2520"] = "1"
    else:
        os.environ.pop("REQUIRE_2520", None)

    def execute(name, script, *args):
        subprocess.run(
            py + [str(HERE / "common" / script), *map(str, args)],
            env=runtime(cache, work, name),
            cwd=work,
            check=True,
        )

    with clock_policy(cfg["clocks"]):
        execute("reference", "reference.py")
        for method in methods:
            for task in cfg["tasks"]:
                options = ["--rounds", cfg["rounds"]] if cfg["rounds"] else ["--probe"]
                execute(method, "bench.py", method, "--task", task, *options)
        if cfg["episodes"]:
            for method in methods:
                for task in cfg["tasks"]:
                    execute(method, "evaluate.py", method, task, "--initial", *range(cfg["episodes"]))

    results = {name: summarize(work, cfg, name) for name in methods}
    report = dict(settings=cfg, results=results)
    summary = json.dumps(report, indent=2, allow_nan=False)
    (work / "summary.json").write_text(summary + "\n")

    def ms(row, key):
        return f"{row[key]:.3f}" if key in row else "–"

    table = [
        "| Runtime | Action failures / frames | Calls per scope | E2E P50 (ms) | Model P50 (ms) | Successes / episodes |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in results.items():
        count = f"{row['successes']}/{row['episodes']}" if row["episodes"] else "–"
        table.append(
            f"| {name} | {len(row['action_failures'])}/{row['frames']} | {row['calls_per_scope']} | "
            f"{ms(row, 'e2e_p50_ms')} | {ms(row, 'model_p50_ms')} | {count} |"
        )
    text = "\n".join(table) + "\n"
    (work / "results.md").write_text(text)
    print(text, work / "summary.json", flush=True)
    if any(v["action_failures"] for v in results.values()):
        print(
            "WARNING: decoded actions exceed tests/limits.json. See action_failures in summary.json.",
            flush=True,
        )
        if cfg["mode"] == "verify":
            raise SystemExit(1)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
