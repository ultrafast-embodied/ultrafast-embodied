"""Legacy comparison with an existing trusted bundle. Use quickstart.py --baselines for a fresh build."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

GPU = Path(__file__).resolve().parents[1] / "RTX-4090"
ENGINES = {"FlashRT": "flashrt_f0", "TensorRT": "tensorrt_graph", "APXINF": "apxinf"}


def task(root, method, run, index, target):
    import numpy as np
    import torch

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (8, 9):
        raise ValueError("Select one RTX 4090")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.environ["NATIVE_ROOT"] = str(root)
    sys.path.insert(0, str(root / "harness"))
    from common import actions_matrix, build_backend, noise, read_obs

    report = json.loads((run / "measurements.json").read_text())
    record = report["tasks"][index]
    limits = json.loads((GPU / "tests/limits.json").read_text())
    inputs = [read_obs(GPU / f"config/held_frames/t{index:02d}_i07_q{q:02d}.npz") for q in (0, 8)]
    timing = record.get("timing", {})
    seeds = timing.get("seeds", [report["seed"]] * 2)
    reference_actions = timing["original_gr00t"]["actions"] if timing else record["reference_actions"]
    noises = [noise(seed) for seed in seeds]
    samples, checks = [], []
    with torch.inference_mode():
        engine, context = build_backend(ENGINES[method], inputs[0], noises[0])
        try:
            if context.prompt != record["language"]:
                raise ValueError("Wrong task prompt")
            for obs, n, reference in zip(inputs, noises, reference_actions, strict=True):
                y = actions_matrix(engine.full(obs, n))
                gold = np.asarray(reference)
                if y.shape != gold.shape or y.shape != (1, 16, 7) or not np.isfinite(y).all():
                    raise ValueError("Unexpected decoded actions")
                delta = y - gold
                errors = dict(relative_action=float(np.linalg.norm(delta) / max(np.linalg.norm(gold), 1e-12)),
                              max_action=float(np.max(np.abs(delta))), action_rmse=float(np.sqrt((delta**2).mean())))
                if any(value > limits[key] for key, value in errors.items()):
                    raise ValueError(f"{method} task {index} failed action checks: {errors}")
                checks.append(errors)
            for i in range(20 + 2 * report["rounds"]):
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                output = engine.full(inputs[i % 2], noises[i % 2])
                ms = (time.perf_counter_ns() - start) / 1e6
                if actions_matrix(output).shape != (1, 16, 7):
                    raise ValueError("Invalid timed action")
                if i >= 20:
                    samples.append(ms)
            clock = subprocess.check_output(["nvidia-smi", "-i", os.getenv("CUDA_VISIBLE_DEVICES") or "0",
                                             "--query-gpu=clocks.gr", "--format=csv,noheader,nounits"], text=True)
        finally:
            if hasattr(engine, "close"):
                engine.close()
    with target.open("x") as stream:
        json.dump(dict(task=index, checks=checks, clock_mhz=int(clock), samples_ms=samples),
                  stream, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="trusted engine bundle with harness/common.py")
    parser.add_argument("--run", type=Path, required=True, help="new 4090 benchmark directory")
    parser.add_argument("--backend", choices=ENGINES, required=True)
    parser.add_argument("--task", type=int, choices=range(10), help=argparse.SUPPRESS)
    parser.add_argument("--target", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    root, run = args.root.resolve(), args.run.resolve()
    if args.task is not None:
        if (not args.target or args.target.parent.parent != run
                or not args.target.parent.name.startswith(args.backend + "-")
                or args.target.name != f"task-{args.task}.json"):
            parser.error("Invalid child output")
        task(root, args.backend, run, args.task, args.target)
        return

    import numpy as np
    summary = json.loads((run / "summary.json").read_text())
    if (summary["gpu"], summary["mode"], summary["passed"], summary["frames_passed"]) != (
            "RTX 4090", "benchmark", True, 20):
        parser.error("Run the full 4090 benchmark first")
    for path in (root / "harness/common.py", root / ENGINES[args.backend] / "engine.py"):
        if not path.is_file():
            parser.error(f"Missing native component {path.relative_to(root)}")
    for name, manifest in (("checkpoint", "weights"), ("nvidia/Cosmos-Reason2-2B", "cosmos")):
        subprocess.run(["sha256sum", "--quiet", "-c", GPU / f"config/{manifest}.sha256"],
                       cwd=root / name, check=True)
    folder = Path(tempfile.mkdtemp(dir=run, prefix=args.backend + "-"))
    print("Native results", folder, flush=True)
    rows = []
    for i in range(10):
        file = folder / f"task-{i}.json"
        subprocess.run([sys.executable, "-B", __file__, "--backend", args.backend, "--root", root,
                        "--run", run, "--task", str(i), "--target", file], check=True)
        rows.append(json.loads(file.read_text()))
    samples = [t for row in rows for t in row["samples_ms"]]
    fast = summary["latency"]["4090_best"]
    if len(samples) != fast["n"] or not np.isfinite(samples).all() or min(samples) <= 0:
        raise ValueError("Invalid or incomplete native timings")
    base = float(np.median(samples))
    result = dict(backend=args.backend, gpu=summary["gpu"], revision=summary["revision"],
                  frames_passed=20, seeds=summary.get("timing_seeds", [summary["seed"]] * 20),
                  n=len(samples), p50_ms=base,
                  p95_ms=float(np.percentile(samples, 95)), optimized_p50_ms=fast["p50_ms"],
                  speedup=base / fast["p50_ms"], clocks_mhz=[r["clock_mhz"] for r in rows],
                  optimized_clocks_mhz=summary["clocks_mhz"])
    (folder / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
