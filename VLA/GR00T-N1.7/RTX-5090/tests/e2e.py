"""Compare independently loaded BF16 and FP8/NVFP4 runtimes on identical CPU inputs."""
import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from bench import FIELDS, task_cases

# Apply the same per-observation decoded-action limits as the RTX 4090 tests.
LIMITS = {"relative_action": 0.05, "max_action": 0.10, "action_rmse": 0.025}


def action_vector(output):
    if set(output) != set(FIELDS):
        raise ValueError("Unexpected action fields")
    values = []
    for field in FIELDS:
        x = output[field]
        if x.shape != (1, 16, 1) or not np.isfinite(x).all():
            raise ValueError(f"Invalid shape or non-finite action in {field}")
        values.append(x)
    return np.concatenate(values, axis=-1).astype(np.float64)


def compare(reference, candidate):
    delta = candidate - reference
    metrics = {
        "relative_action": float(np.linalg.norm(delta) / max(np.linalg.norm(reference), 1e-12)),
        "max_action": float(np.abs(delta).max()),
        "action_rmse": float(np.sqrt(np.mean(delta**2))),
    }
    metrics["passed"] = all(metrics[k] <= limit for k, limit in LIMITS.items())
    return metrics


class Eager:
    """Isaac-GR00T BF16 baseline with CPU preprocessing and CPU decoding."""

    def __init__(self, checkpoint, prompt):
        from engine.runtime import load_model
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor

        self.processor = Gr00tN1d7Processor.from_pretrained(
            checkpoint, model_name=os.environ["GR00T_COSMOS_PATH"])
        self.processor.eval()
        self.model = load_model(checkpoint)
        self.tag = EmbodimentTag.LIBERO_PANDA
        self.language = self.processor.modality_configs[self.tag.value]["language"].modality_keys[0]
        self.prompt = prompt
        if self.model.action_head.num_inference_timesteps != 4:
            raise ValueError("Expected a four-step denoiser")

    def initial_noise(self, *, size, device, dtype):
        # The pinned action head samples once per request. Inject the same CPU
        # noise tensor passed to Runtime.infer, including the transfer in timing.
        if self.noise is None or tuple(size) != tuple(self.noise.shape):
            raise RuntimeError("Unexpected random draw in the BF16 model")
        noise, self.noise = self.noise, None
        return noise.to(device=device, dtype=dtype)

    def infer(self, obs, noise):
        self.noise = noise
        inputs = self.processor.process_observation({**obs, self.language: [self.prompt]}, self.tag)
        self.tokens = inputs["input_ids"].shape[1]
        pred = self.model.get_action(dict(inputs))
        if self.noise is not None:
            raise RuntimeError("Reference did not consume the supplied noise")
        return self.processor.decode_action(pred.action_pred.float().cpu().numpy(), self.tag)


def measure(infer, cases, args):
    def run(i):
        result = infer(*cases[i % len(cases)])
        return {k: v.astype(np.float32, copy=False) for k, v in result.items()}

    # Both APIs return CPU arrays. Check every case, then replay case zero.
    vectors = [action_vector(run(i)) for i in range(len(cases))]
    np.testing.assert_array_equal(vectors[0], action_vector(run(0)))
    if getattr(args, "verify_only", False):
        return vectors, []
    for i in range(args.warmup):
        run(i)
    samples = []
    for i in range(args.repeat):
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        output = run(i)
        samples.append((time.perf_counter_ns() - start) / 1e6)
        del output
    return vectors, samples


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=int, choices=range(10), required=True)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=200)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.warmup < 0 or args.repeat < 1:
        parser.error("Use --warmup >= 0 and --repeat >= 1")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        parser.error("Select an RTX 5090")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from engine import Runtime

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    np.random.seed(0)
    prompt, cases, frames, seeds = task_cases(args.task)
    checkpoint = os.environ["GR00T_CHECKPOINT"]
    # Quantization mutates modules in place. Finish the independent eager run
    # before constructing the optimized instance and release its GPU storage.
    baseline = Eager(checkpoint, prompt)
    with patch.object(torch, "randn", new=baseline.initial_noise):
        gold, base_ms = measure(baseline.infer, cases, args)
    tokens = baseline.tokens
    del baseline
    gc.collect()
    torch.cuda.empty_cache()

    candidate = Runtime(checkpoint, (256, 256), prompt)
    try:
        if candidate.fixed["input_ids"].shape[1] != tokens:
            raise ValueError("Optimized prompt token count changed")
        actual, fast_ms = measure(candidate.infer, cases, args)
    finally:
        candidate.close()
    checks = [dict(seed=seeds[i], **compare(g, y)) for i, (g, y) in enumerate(zip(gold, actual))]
    samples = {"eager_bf16": base_ms, "5090_best": fast_ms}
    report = dict(tokens=tokens, task=args.task, prompt=prompt, input="held_frames", frames=frames,
                  thresholds=LIMITS, checks=checks, passed=len(checks) == 2 and all(c["passed"] for c in checks))
    if not args.verify_only:
        latency = {k: {"p50_ms": float(np.median(v)), "p95_ms": float(np.percentile(v, 95))}
                   for k, v in samples.items()}
        report.update(warmup=args.warmup, repeat=args.repeat, latency=latency,
                      speedup=latency["eager_bf16"]["p50_ms"] / latency["5090_best"]["p50_ms"])
    args.output.write_text(json.dumps(dict(report, samples_ms=samples), indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    if not report["passed"]:
        print("Decoded actions exceed the specified tolerances", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
