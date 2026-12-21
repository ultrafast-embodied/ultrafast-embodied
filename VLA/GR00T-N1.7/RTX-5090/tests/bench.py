"""Held LIBERO observations and CPU-to-CPU latency benchmark."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

FIELDS = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")
FRAMES = Path(__file__).resolve().parents[2] / "RTX-4090/config/held_frames"


def task_cases(task):
    """Match the 4090 timing frames and noise seeds, including repeated prompt lengths."""
    cases, frames, seeds = [], [], []
    prompt = None
    for j, query in enumerate((0, 8)):
        path = FRAMES / f"t{task:02d}_i07_q{query:02d}.npz"
        with np.load(path, allow_pickle=False) as data:
            images, state = data["images"], data["state"]
            instruction = str(data["prompt"].item())
            if int(data["task_id"].item()) != task or prompt not in (None, instruction):
                raise ValueError(f"Mismatched LIBERO task: {path.name}")
            prompt = instruction
        obs = {"video.image": images[0][None, None], "video.wrist_image": images[1][None, None]}
        for i, key in enumerate(FIELDS):
            obs["state." + key] = state[i:i + (2 if key == "gripper" else 1)][None, None]
        seed = 80504 + task * 2 + j
        noise = torch.randn((1, 40, 132), dtype=torch.bfloat16, generator=torch.Generator().manual_seed(seed))
        cases.append((obs, noise))
        frames.append(path.name)
        seeds.append(seed)
    return prompt, cases, frames, seeds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=os.getenv("GR00T_CHECKPOINT"))
    parser.add_argument("--task", type=int, choices=range(10), default=0)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=200)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeat < 1 or args.warmup < 0:
        parser.error("Use --repeat >= 1 and --warmup >= 0")
    if not args.checkpoint or not os.getenv("GR00T_COSMOS_PATH"):
        parser.error("Set GR00T_CHECKPOINT and GR00T_COSMOS_PATH to local model directories")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        parser.error("Select an RTX 5090 (SM 120) with CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    # Unified layout: select this version's engine when launched from any directory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from engine import Runtime

    prompt, cases, frames, seeds = task_cases(args.task)
    runtime = Runtime(args.checkpoint, (256, 256), prompt)
    try:
        length = runtime.fixed["input_ids"].shape[1]

        def run(i):
            result = runtime.infer(*cases[i % len(cases)])
            return {k: v.astype(np.float32, copy=False) for k, v in result.items()}

        sample = run(0)
        if set(sample) != set(FIELDS) or not all(np.isfinite(x).all() for x in sample.values()):
            raise RuntimeError("Missing or non-finite action outputs")
        for i in range(args.warmup):
            run(i)
        samples = []
        for i in range(args.repeat):
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            run(i)
            samples.append((time.perf_counter_ns() - start) / 1e6)
        report = {
            "gpu": torch.cuda.get_device_name(),
            "tokens": length,
            "input": "held_frames", "task": args.task, "frames": frames, "seeds": seeds,
            "warmup": args.warmup,
            "repeat": args.repeat,
            "p50_ms": float(np.median(samples)),
            "p95_ms": float(np.percentile(samples, 95)),
            "action_shapes": {k: list(v.shape) for k, v in sample.items()},
        }
        print(json.dumps(report, indent=2))
        if args.output:
            args.output.write_text(json.dumps(dict(report, samples_ms=samples), indent=2) + "\n")
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
