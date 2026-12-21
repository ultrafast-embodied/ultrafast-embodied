"""Time the original Isaac CUDA graph first, then 4090_best, in fresh task processes."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np

ORDER = ("original_gr00t", "4090_best")
CLOCK = 2520
WARMUP = 10
FIELDS = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")
DEVICE = os.getenv("CUDA_VISIBLE_DEVICES") or "0"


def query(fields):
    return subprocess.check_output(["nvidia-smi", "-i", DEVICE, "--query-gpu=" + fields,
                                    "--format=csv,noheader,nounits"], text=True).strip()


@contextmanager
def clock_policy(mode):
    """Only an explicit --lock-clocks request changes the selected device."""
    if mode != "lock":
        yield
        return
    index = str(int(query("index")))
    busy = subprocess.check_output(["nvidia-smi", "-i", index, "--query-compute-apps=pid",
                                    "--format=csv,noheader,nounits"], text=True).strip()
    if busy:
        raise RuntimeError("Cannot lock an occupied GPU. Reserve one idle RTX 4090.")
    smi = ([] if os.geteuid() == 0 else ["sudo", "-n"]) + ["/usr/bin/nvidia-smi", "-i", index]

    def interrupted(signum, frame):
        raise SystemExit(128 + signum)

    signals = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)
    handlers = {sig: signal.signal(sig, interrupted) for sig in signals}
    try:
        subprocess.run(smi + ["-lgc", f"{CLOCK},{CLOCK}"], check=True)
        try:
            yield
        finally:
            for sig in signals:
                signal.signal(sig, signal.SIG_IGN)
            subprocess.run(smi + ["-rgc"], check=True)
            print("GPU clock lock reset", flush=True)
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def fixtures(task):
    folder = Path(os.environ["ASSETS"]) / "held_frames"
    rows = []
    for frame in (0, 8):
        path = folder / f"t{task:02d}_i07_q{frame:02d}.npz"
        with np.load(path, allow_pickle=False) as z:
            rows.append((path.name, z["images"], z["state"], str(z["prompt"].item())))
    if rows[0][3] != rows[1][3]:
        raise ValueError("Mismatched prompts")
    return rows


def matrix(out):
    if set(out) != set(FIELDS):
        raise ValueError("Unexpected action fields")
    result = np.concatenate([out[k] for k in FIELDS], axis=-1)
    if result.shape != (1, 16, 7) or not np.isfinite(result).all():
        raise ValueError("Invalid decoded actions")
    return result


def timing_schedule(rounds, clocks):
    """Use the same warmup, clock checks and alternating scope order for every policy."""
    checks = {0, rounds // 4 - 1, rounds // 2 - 1, 3 * rounds // 4 - 1, rounds - 1}
    for iteration in range(WARMUP + rounds):
        done = iteration - WARMUP
        if done >= 0 and done in checks:
            clock = list(map(int, query("clocks.gr,clocks.mem").split(",")))
            clocks.append(clock)
            if os.getenv("GROOT_CLOCK_POLICY", "strict") != "observe" and clock[0] != CLOCK:
                raise RuntimeError(f"Expected {CLOCK} MHz, observed {clock[0]} MHz")
        for j in range(2):
            for scope in (("cpu", "model") if (j + iteration) % 2 == 0 else ("model", "cpu")):
                yield j, scope, done >= 0


def measure(engine, observations, noises, original, rounds):
    import torch

    def stage(obs, noise):
        if original:
            engine._stage(obs, noise)
        else:
            # Prepare the same device inputs as Runtime.infer, outside the replay timer.
            with torch.cuda.stream(engine.s):
                engine._pack(obs, noise)
                engine.images.copy_(engine.himage, non_blocking=True)
                engine.raw.copy_(engine.hraw, non_blocking=True)
                engine.n.copy_(engine.hnoise, non_blocking=True)

    replay = engine.replay if original else engine.start.replay
    raw = engine.action if original else engine.x
    if not raw.is_cuda or tuple(raw.shape) != (1, 40, 132):
        raise ValueError("Expected a device action tensor of shape [1, 40, 132]")
    actions = []
    for obs, noise in zip(observations, noises, strict=True):
        actions.append(matrix(engine.infer(obs, noise)).tolist())
        expected = raw.cpu().clone()
        stage(obs, noise)
        torch.cuda.synchronize()
        replay()
        torch.cuda.synchronize()
        if not torch.isfinite(raw).all() or not torch.equal(expected, raw.cpu()):
            raise ValueError("Full request and staged replay disagree")

    samples = {"cpu": [[], []], "model": [[], []]}
    clocks = []
    for j, scope, record in timing_schedule(rounds, clocks):
        if scope == "model":
            stage(observations[j], noises[j])
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            replay()
            torch.cuda.synchronize()
            ms = (time.perf_counter_ns() - start) / 1e6
        else:
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            out = engine.infer(observations[j], noises[j])
            ms = (time.perf_counter_ns() - start) / 1e6
            matrix(out)
        if not 0 < ms < 2000:
            raise ValueError("Invalid timing")
        if record:
            samples[scope][j].append(ms)
    return dict(samples_ms=samples, clocks=clocks, actions=actions)


def run_task(method, task, rounds):
    import torch
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (8, 9):
        raise RuntimeError("Select one RTX 4090")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(2601)
    rows = fixtures(task)
    prompt = rows[0][-1]
    seeds = [80504 + task * 2 + j for j in range(2)]
    checkpoint = os.environ["CHECKPOINT"]
    with torch.inference_mode():
        noises = [torch.randn((1, 40, 132), dtype=torch.bfloat16,
                              generator=torch.Generator().manual_seed(s)) for s in seeds]
        if method == ORDER[0]:
            from tests.original_gr00t import Baseline, load_policy, observation
            engine = Baseline(load_policy(checkpoint), prompt)
        else:
            from runtime import Runtime, obs_from_arrays as observation
            engine = Runtime(checkpoint, (256, 256), prompt, variant="4090_best")
        try:
            obs = [observation(*row[1:]) for row in rows]
            result = measure(engine, obs, noises, method == ORDER[0], rounds)
        finally:
            engine.close()
    return dict(result, method=method, task=task, seeds=seeds, fixtures=[r[0] for r in rows], prompt=prompt)


def benchmark(path, rounds):
    report = json.loads(path.read_text())
    if not report["correctness_passed"] or report["variant"] != ORDER[1] or len(report["tasks"]) != 10:
        raise ValueError("Complete the 4090_best checks before benchmarking")
    dest = path.parent / "timing"
    dest.mkdir()
    # Isaac resolves the backbone ID relative to its working directory in offline mode.
    model = dest / "nvidia/Cosmos-Reason2-2B"
    model.parent.mkdir()
    model.symlink_to(Path(os.environ["COSMOS"]).resolve(strict=True), target_is_directory=True)
    policy = os.getenv("GROOT_CLOCK_POLICY", "strict")
    if policy not in ("lock", "strict", "observe"):
        raise ValueError("Unknown clock policy")
    report.update(passed=False, rounds=rounds, warmups=WARMUP, clock_policy=policy, clocks=[],
                  measurements={}, summary={}, timing_order=list(ORDER), timing_threads=4)
    path.write_text(json.dumps(report, indent=1))
    python = [sys.executable, "-B", "-u"] + (["-S"] if sys.flags.no_site else [])
    env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1")
    with clock_policy(policy):
        for method in ORDER:
            samples = []
            for task, record in enumerate(report["tasks"]):
                file = dest / f"{method}-{task:02d}.json"
                subprocess.run(python + [str(Path(__file__).resolve()), "--method", method, "--task",
                                         str(task), "--out", file, "--rounds", str(rounds)],
                               env=env, cwd=dest, check=True)
                row = json.loads(file.read_text())
                if (row["method"] != method or row["task"] != task or record["language"] != row["prompt"]
                        or not row["clocks"] or any(len(group) != rounds for groups in row["samples_ms"].values()
                                                   for group in groups)):
                    raise ValueError(f"Incomplete measurement for {method} task {task}")
                timing = record.setdefault("timing", dict(fixtures=row["fixtures"], seeds=row["seeds"]))
                if (timing["fixtures"], timing["seeds"]) != (row["fixtures"], row["seeds"]):
                    raise ValueError("Input mismatch")
                timing[method] = dict(clocks_mhz=row["clocks"], actions=row["actions"])
                report["clocks"].extend(c[0] for c in row["clocks"])
                vals = row["samples_ms"]
                for j in range(2):
                    samples.extend(zip(vals["cpu"][j], vals["model"][j], strict=True))
                print(method, task, "P50 ms", np.median(samples[-2 * rounds:], axis=0).tolist(), flush=True)
            if len(samples) != 20 * rounds:
                raise ValueError("Incomplete suite")
            report["measurements"][method] = samples
            report["summary"][method] = dict(n=len(samples), median=np.median(samples, 0).tolist(),
                                              p95=np.percentile(samples, 95, axis=0).tolist())
            path.write_text(json.dumps(report, indent=1, allow_nan=False))
    report["clock_in_range"] = all(c == CLOCK for c in report["clocks"])
    medians = [np.asarray(report["summary"][name]["median"]) for name in ORDER]
    report["speedups"] = {ORDER[0]: (medians[0] / medians[1]).tolist()}
    report["passed"] = report["clock_in_range"] or policy == "observe"
    path.write_text(json.dumps(report, indent=1, allow_nan=False))
    if not report["passed"]:
        raise SystemExit("Clock requirement failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--method", choices=ORDER, help=argparse.SUPPRESS)
    parser.add_argument("--task", type=int, choices=range(10), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.rounds < 1 or (args.task is None) != (args.method is None):
        parser.error("Invalid task or sample count")
    if args.method is None:
        benchmark(args.out.resolve(), args.rounds)
    else:
        with args.out.open("x") as fp:
            json.dump(run_task(args.method, args.task, args.rounds), fp, allow_nan=False)
