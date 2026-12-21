"""Time GR00T Official without installing any fixed-shape or CUDA Graph bindings."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

if __package__:
    from . import bench
else:
    import bench


def measure(task, rounds):
    import torch
    if __package__:
        from .original_gr00t import decode, load_policy, observation, preprocess
    else:
        from original_gr00t import decode, load_policy, observation, preprocess

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(2601)
    rows = bench.fixtures(task)
    seeds = [80504 + 2 * task + j for j in range(2)]
    obs = [observation(*row[1:]) for row in rows]
    policy = load_policy(os.environ["CHECKPOINT"])
    model = policy.model
    if (not policy.strict or model.training or model.dtype != torch.bfloat16
            or model.action_head.num_inference_timesteps != 4):
        raise ValueError("Expected the default strict BF16 policy with four denoising steps")

    def stage(j):
        return {k: v.cuda() for k, v in preprocess(policy, obs[j]).items()}

    def start(j):
        # Keep the native GPU noise draw inside get_action. Only seeding is untimed.
        torch.manual_seed(seeds[j])
        torch.cuda.synchronize()
        return time.perf_counter_ns()

    errors = []
    for j in range(2):
        start(j)
        expected = bench.matrix(policy.get_action(obs[j])[0])
        with torch.inference_mode():
            payload = stage(j)
            start(j)
            pred = model.get_action(inputs=payload)["action_pred"]
            if not pred.is_cuda or tuple(pred.shape) != (1, 40, 132):
                raise ValueError("Expected a GPU action tensor with shape [1, 40, 132]")
            actual = bench.matrix(decode(policy, pred, obs[j]))
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
        errors.append(float(np.max(np.abs(expected - actual))))

    samples = {"cpu": [[], []], "model": [[], []]}
    clocks = []
    if rounds:
        for j, scope, record in bench.timing_schedule(rounds, clocks):
            if scope == "model":
                with torch.inference_mode():
                    payload = stage(j)
                    t0 = start(j)
                    pred = model.get_action(inputs=payload)
                    torch.cuda.synchronize()
                    ms = (time.perf_counter_ns() - t0) / 1e6
            else:
                t0 = start(j)
                output = policy.get_action(obs[j])
                ms = (time.perf_counter_ns() - t0) / 1e6
                bench.matrix(output[0])
            if not 0 < ms < 2000:
                raise ValueError("Invalid timing")
            if record:
                samples[scope][j].append(ms)
    return dict(task=task, seeds=seeds, fixtures=[r[0] for r in rows], samples_ms=samples,
                clocks=clocks, action_max_abs_error=errors)


def summarize(rows, tasks, rounds, clock_policy):
    if not tasks or len(set(tasks)) != len(tasks) or [r["task"] for r in rows] != tasks:
        raise ValueError("Incomplete or duplicate task records")
    for row in rows:
        task = row["task"]
        if (row["fixtures"] != [f"t{task:02d}_i07_q{q:02d}.npz" for q in (0, 8)]
                or row["seeds"] != [80504 + 2 * task + j for j in range(2)]
                or len(row["action_max_abs_error"]) != 2
                or any(not np.isfinite(x) or x < 0 for x in row["action_max_abs_error"])
                or (rounds and not row["clocks"])):
            raise ValueError(f"Invalid frame records for task {task}")
    result = dict(variant="gr00t_official", input="held_frames", frames_passed=2 * len(rows),
                  max_staged_action_error=max(max(r["action_max_abs_error"]) for r in rows),
                  passed=True, tasks=tasks, timing_threads=4,
                  timing_seeds=[s for r in rows for s in r["seeds"]],
                  noise="Native GPU noise generation with a fixed seed per observation.")
    if not rounds:
        return result
    clocks = [gr for r in rows for gr, mem in r["clocks"]]
    matched = all(gr == bench.CLOCK for gr in clocks)
    if not matched and clock_policy != "observe":
        raise ValueError("Clock requirement failed")
    latency = {"n": 2 * len(rows) * rounds}
    for scope, prefix in (("cpu", ""), ("model", "model_")):
        arr = np.asarray([row["samples_ms"][scope] for row in rows])
        if arr.shape != (len(tasks), 2, rounds) or not ((arr > 0) & (arr < 2000)).all():
            raise ValueError(f"Invalid or incomplete {scope} timings")
        latency[prefix + "p50_ms"], latency[prefix + "p95_ms"] = np.percentile(arr, [50, 95])
    return dict(result, latency={"gr00t_official": latency}, warmups_per_frame=bench.WARMUP,
                calls_per_frame=rounds, clocks_mhz=clocks, clock_policy=clock_policy, clock_in_range=matched)


def run(tasks, rounds):
    mode = os.environ.get("GROOT_CLOCK_POLICY", "observe")
    python = [sys.executable, "-B", "-u"] + (["-S"] if sys.flags.no_site else [])
    rows = []
    with bench.clock_policy(mode):
        for task in tasks:
            subprocess.run(python + [__file__, "--worker", str(task), "--rounds", str(rounds)], check=True)
            row = json.loads(Path(f"official-{task:02d}.json").read_text())
            rows.append(row)
            print("GR00T Official", task, "max action errors", row["action_max_abs_error"], flush=True)
    result = summarize(rows, tasks, rounds, mode)
    Path("measurements.json").write_text(json.dumps({"tasks": rows}, allow_nan=False) + "\n")
    Path("official.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=int, choices=range(10), nargs="+", default=list(range(10)))
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--worker", type=int, choices=range(10), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is None:
        run(args.tasks, args.rounds)
    else:
        with Path(f"official-{args.worker:02d}.json").open("x") as fp:
            json.dump(measure(args.worker, args.rounds), fp, allow_nan=False)
