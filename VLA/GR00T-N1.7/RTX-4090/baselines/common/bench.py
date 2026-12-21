"""Matched LIBERO-10 checks and per-observation native-runtime latency measurements."""

import argparse
import json
from pathlib import Path
import os
import statistics
import subprocess
import time
import numpy as np
import torch
from common import ROOT, read_obs, noise, build_backend, actions_matrix, save


def elapsed(fn, sync_end=True):
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    out = fn()
    if sync_end:
        torch.cuda.synchronize()
    return (time.perf_counter_ns() - start) / 1e6, out


def clock():
    value = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            os.environ["CUDA_VISIBLE_DEVICES"],
            "--query-gpu=clocks.current.graphics,clocks.current.memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    if os.getenv("REQUIRE_2520") and int(value.split(",")[0]) != 2520:
        raise RuntimeError(f"Clock changed {value}")
    return value


def compare(actual, reference):
    a = actual.float().flatten()
    b = reference.float().flatten()
    return dict(
        relative_l2=float((a - b).norm() / b.norm()),
        cosine=float(torch.nn.functional.cosine_similarity(a, b, dim=0)),
        max_abs=float((a - b).abs().max()),
    )


def raw_result(backend, ctx, obs, n):
    source = getattr(backend, "check_raw", None)
    if source is None:
        x = backend.model(backend.stage(obs, n))
    else:
        x = source(obs, n)
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x)
    assert isinstance(x, torch.Tensor) and tuple(x.shape) == (1, 40, 132) and torch.isfinite(x).all(), (
        type(x),
        getattr(x, "shape", None),
    )
    return x.detach().float().clone().cpu()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=("apxinf", "flashrt", "tensorrt"))
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--task", type=int, default=0)
    a = parser.parse_args()
    limits = json.loads((Path(__file__).resolve().parents[2] / "tests/limits.json").read_text())
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    paths = sorted((ROOT / "inputs/held").glob(f"t{a.task:02d}_*.npz"))
    assert len(paths) == 2
    ref = torch.load(ROOT / "receipts/reference_raw.pt", weights_only=True, map_location="cpu")
    obs = [read_obs(x) for x in paths]
    ns = [noise(ref[x.name]["seed"]) for x in paths]
    backend, ctx = build_backend(a.method, obs[0], ns[0])
    try:
        rows = {}
        for path, o, n in zip(paths, obs, ns, strict=True):
            x = raw_result(backend, ctx, o, n)
            cpu = backend.full(o, n)
            physical = actions_matrix(cpu)
            expected = ref[path.name]
            decoded = actions_matrix({k: v.numpy() for k, v in expected["decoded"].items()})
            cpu_raw = actions_matrix(ctx.io.decode(x, o))
            assert np.isfinite(physical).all() and physical.shape == decoded.shape == (1, 16, 7)
            delta = physical.astype(np.float64) - decoded
            errors = dict(
                relative_action=float(np.linalg.norm(delta) / max(np.linalg.norm(decoded), 1e-12)),
                max_action=float(np.max(np.abs(delta))),
                action_rmse=float(np.sqrt((delta**2).mean())),
            )
            exceeded = [k for k, v in errors.items() if v > limits[k]]
            rows[path.name] = dict(
                errors=errors,
                exceeded=exceeded,
                raw_7x16=compare(x[:, :16, :7], expected["raw"][:, :16, :7]),
                raw_all=compare(x, expected["raw"]),
                decoded_shape=list(physical.shape),
                physical_l2=compare(torch.from_numpy(physical), torch.from_numpy(decoded)),
                same_scope_outputs_max_abs=float(np.abs(cpu_raw - physical).max()),
            )
        first = raw_result(backend, ctx, obs[0], ns[0])
        different_noise = raw_result(backend, ctx, obs[0], ns[1])
        cameras = {}
        for camera in obs[0]["video"]:
            changed = {**obs[0], "video": {**obs[0]["video"], camera: obs[1]["video"][camera]}}
            assert not np.array_equal(changed["video"][camera], obs[0]["video"][camera])
            xx = raw_result(backend, ctx, changed, ns[0])
            cameras[camera] = float((xx[:, :16, :7] - first[:, :16, :7]).abs().max())
        repeat = raw_result(backend, ctx, obs[0], ns[0])
        sensitivity = dict(
            cameras=cameras,
            noise=float((different_noise[:, :16, :7] - first[:, :16, :7]).abs().max()),
            identical_repeat=float((repeat - first).abs().max()),
        )
        meta = dict(
            entry=getattr(backend, "entry", a.method),
            precision=getattr(backend, "precision", None),
            prompt=ctx.prompt,
            checks=rows,
            sensitivity=sensitivity,
        )
        save(ROOT / "probes" / a.method / f"t{a.task:02d}.json", meta)
        print(a.method, "action checks", {k: r["exceeded"] for k, r in rows.items()}, flush=True)
        if sensitivity["noise"] <= 0 or min(cameras.values()) <= 0:
            raise ValueError("Expected sensitivity to both cameras and noise")
        if sensitivity["identical_repeat"] or any(r["same_scope_outputs_max_abs"] for r in rows.values()):
            raise ValueError("Mismatch between repeated or staged and end-to-end actions")
        if a.probe:
            return
        staged = [backend.stage(o, n) for o, n in zip(obs, ns, strict=True)]
        scopes = {k: [[] for _ in obs] for k in ("cpu", "model")}
        clocks = []
        for iteration in range(10 + a.rounds):
            if iteration in (10, 9 + a.rounds) or (iteration >= 10 and (iteration - 9) % 25 == 0):
                clocks.append(clock())
            for j in range(len(obs)):
                for scope in ("cpu", "model") if (j + iteration) % 2 == 0 else ("model", "cpu"):
                    if scope == "cpu":
                        ms, out = elapsed(lambda: backend.full(obs[j], ns[j]), sync_end=False)
                        assert actions_matrix(out).shape[-1] == 7
                    elif hasattr(backend, "measure_model_ms"):
                        ms = backend.measure_model_ms(staged[j])
                        if isinstance(ms, tuple):
                            ms = ms[0]
                    else:
                        ms, out = elapsed(lambda: backend.model(staged[j]))
                        assert isinstance(out, torch.Tensor) and out.is_cuda and out.shape == (1, 40, 132)
                    assert 0 < float(ms) < 2000
                    if iteration >= 10:
                        scopes[scope][j].append(float(ms))
        assert all(len(s) == a.rounds for scope in scopes.values() for s in scope)
        med = {k: statistics.median(x for s in group for x in s) for k, group in scopes.items()}
        per = {k: [statistics.median(x) for x in group] for k, group in scopes.items()}
        record = dict(
            **meta,
            samples_ms=scopes,
            median_ms=med,
            per_fixture_p50_ms=per,
            clocks=clocks,
            cpu_stop="CPU actions returned",
            model_stop="synchronized complete device action",
            fixtures=[p.name for p in paths],
            seeds=[ref[p.name]["seed"] for p in paths],
            warmups_per_fixture_scope=10,
            measured_per_fixture_scope=a.rounds,
        )
        target = ROOT / "reports/suite-speed" / a.method / f"t{a.task:02d}.json"
        save(target, record)
        print("MEASURED", a.method, med, flush=True)
    finally:
        if hasattr(backend, "close"):
            backend.close()


if __name__ == "__main__":
    main()
