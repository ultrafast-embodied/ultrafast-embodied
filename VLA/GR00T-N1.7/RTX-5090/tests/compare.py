"""RTX 5090 five-way comparison and three-way block profiling. Run via quickstart.py."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TASKS = tuple(range(10))
WARMUP, REPEAT = 20, 200
OURS, FLASH, TRT, EAGER = "5090_best", "flashrt_nvfp4", "trt_optimized", "pytorch_eager"
GRAPH = "pytorch_graph"


def fingerprint(cases):
    digest = hashlib.sha256()
    for obs, noise in cases:
        for key, value in sorted(obs.items()):
            digest.update(key.encode())
            digest.update(value.tobytes())
        digest.update(noise.float().numpy().tobytes())
    return digest.hexdigest()


def nested(obs, key, prompt):
    return dict(video={k[6:]: v for k, v in obs.items() if k.startswith("video.")},
                state={k[6:]: v for k, v in obs.items() if k.startswith("state.")},
                language={key: [[prompt]]})


def official(cfg, view, engines, marks):
    """Use the pinned Gr00tPolicy for both the eager and TRT paths."""
    import torch
    from support import local_weights
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    with local_weights(cfg):
        policy = Gr00tPolicy(cfg["embodiment_tag"], str(view), device="cuda")
    model = policy.model
    head = model.action_head
    if engines:
        from trt_adapter import enable
        enable(policy, engines)
    if marks:
        marks.install_official(model)

    # Observe the first request only. Ensure the engines see the same token stream.
    layout = {}
    prepare = model.prepare_input

    def collect(inputs, *a, **kw):
        b, h = prepare(inputs, *a, **kw)
        for k in ("input_ids", "image_grid_thw"):
            layout[k] = b[k] if k in b else inputs[k]
        model.prepare_input = prepare
        return b, h

    model.prepare_input = collect
    if not engines:
        original = torch.randn
        given = None

        def fixed(*a, **kw):
            nonlocal given
            size = kw.get("size", a[0] if len(a) == 1 else a)
            if isinstance(size, (list, tuple)) and tuple(size) == (1, 40, 132):
                if given is None or kw.get("dtype") != given.dtype:
                    raise RuntimeError("Unexpected initial noise request")
                noise, given = given, None
                return noise
            return original(*a, **kw)

        # Each worker exits immediately after measuring one path.
        torch.randn = fixed

    def invoke(obs, noise):
        nonlocal given
        if engines:
            head.init_actions.copy_(noise)
        else:
            given = noise.to("cuda")
        result = policy.get_action(obs)[0]
        if not engines and given is not None:
            raise RuntimeError("Action head did not consume the supplied noise")
        return result

    return policy, layout, invoke


def gpu_state():
    fields = "uuid,clocks.sm,clocks.mem,power.draw,temperature.gpu"
    row = subprocess.check_output(
        ["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"], "--query-gpu=" + fields,
         "--format=csv,noheader,nounits"], text=True).strip()
    return dict(zip(fields.split(","), row.split(", "), strict=True))


def measure(args, cfg, view, cases, prompt, name, task, mode, out):
    import numpy as np
    import torch
    from e2e import action_vector

    parts = {}
    marks = None
    if mode != "plain":
        import block_markers as marks
        marks.initialize(args.run / "markers.so", mode == "blocks")
    references = []
    if name == GRAPH:
        from unittest.mock import patch
        sys.path.insert(0, str(ROOT / "baselines"))
        from pytorch_graph import OfficialGraph
        # Exercise the exact Eager policy on all probes before capturing this model.
        with patch.object(torch, "randn", torch.randn):
            policy, _, eager = official(cfg, view, None, None)
            for obs, noise in cases:
                references.append(action_vector(eager(nested(obs, policy.language_key, prompt), noise)))
        rt = OfficialGraph(policy, marks)
        if mode == "blocks":
            marks.install_host(rt, parts)
        layout, invoke = rt.layout, rt.infer
    elif name == FLASH:
        from support import configure
        configure(cfg, args.flashrt)
        import runtime
        if marks:
            marks.install_flashrt()
        rt = runtime.Runtime(str(view), (256, 256), prompt, recipe="nvfp4", config=cfg)
        if mode == "blocks":
            marks.install_host(rt, parts)
        layout, invoke = rt.layout, rt.infer
    elif name == OURS:
        sys.path.insert(0, str(ROOT / "src"))
        from engine import Runtime
        if marks:
            marks.install_ours(Runtime)
        rt = Runtime(os.environ["GR00T_CHECKPOINT"], (256, 256), prompt)
        layout, invoke = rt.fixed, rt.infer
    else:
        engines = args.run / "trt" if name == TRT else None
        rt, layout, invoke = official(cfg, view, engines, marks)

    digest = fingerprint(cases)
    if name != OURS:
        cases = [(nested(o, rt.language_key, prompt), n) for o, n in cases]

    def call(i):
        act = invoke(*cases[i % len(cases)])
        return {k: v.astype(np.float32, copy=False) for k, v in act.items()}

    def check_graph():
        if name == TRT:
            runner = rt.model.action_head._trt_optimization_runner
            if runner._graph_state is None or runner._capture_failed or runner._eager_signatures_warned:
                raise RuntimeError("TensorRT action graph was not captured or fell back to eager")

    vectors = []
    for i in range(len(cases)):
        parts.clear()
        vectors.append(action_vector(call(i)).tolist())
    check_graph()
    checks = []
    if name == GRAPH:
        from e2e import compare
        for ref, actual in zip(references, vectors, strict=True):
            checks.append(compare(ref, np.asarray(actual)))
        if not all(x["passed"] for x in checks):
            raise RuntimeError(f"PyTorch Graph differs from paired Eager: {checks}")
    ids = layout["input_ids"].cpu().tolist()
    grid = layout["image_grid_thw"].cpu().tolist()
    tokens = len(ids[0])
    if not 129 <= tokens <= 160 or grid != [[1, 16, 16]] * 2:
        raise RuntimeError(f"Unexpected layout {len(ids[0])}, {grid}")
    import gr00t
    if not Path(gr00t.__file__).resolve().is_relative_to(Path(cfg["reference"]).resolve()):
        raise RuntimeError("The imported Isaac-GR00T is outside the pinned checkout")
    for i in range(WARMUP):
        parts.clear()
        call(i)
    before = gpu_state()
    rows = []
    for i in range(REPEAT):
        parts.clear()
        if marks:
            marks.buffer.zero_()
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        result = call(i)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        del result
        row = {"cpu": elapsed}
        if marks:
            row.update(marks.read(elapsed, parts, name == FLASH, name == GRAPH))
        rows.append(row)
    after = gpu_state()
    check_graph()
    if name == TRT:
        from trt.trt_model_forward import close_tensorrt_engines
        close_tensorrt_engines(rt)
    elif name in (OURS, FLASH, GRAPH):
        rt.close()
    report = dict(task=task, backend=name, tokens=tokens, prompt=prompt, mode=mode, input_sha256=digest,
                  gpu_before=before, gpu_after=after,
                  ids=ids, grid=grid, actions=vectors, cpu_affinity=sorted(os.sched_getaffinity(0)),
                  samples_ms=rows, p50_ms={k: median(r[k] for r in rows) for k in rows[0]})
    if name == GRAPH:
        report["eager_checks"] = checks
    out.write_text(json.dumps(report, allow_nan=False) + "\n")


def worker(args):
    import numpy as np
    import torch
    from bench import task_cases
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    np.random.seed(0)
    sys.path.insert(0, str(ROOT / "baselines/flashrt"))
    from support import REFERENCE
    cfg = dict(reference=os.environ["ISAAC"], reference_commit=REFERENCE,
               cosmos_checkpoint=os.environ["GR00T_COSMOS_PATH"], embodiment_tag="LIBERO_PANDA")
    view = Path(os.environ["GR00T_CHECKPOINT"])
    name, task_id, mode, out = args.worker
    task = int(task_id)
    prompt, cases, _, _ = task_cases(task)
    if name == TRT:
        sys.path.insert(0, str(Path(cfg["reference"]) / "scripts/deployment"))
    if mode == "build":
        from trt_adapter import generate
        with tempfile.TemporaryDirectory(dir=args.run, prefix="onnx-") as tmp:
            generate(Path(out), Path(tmp), cfg, view,
                     lambda policy: nested(cases[0][0], policy.language_key, prompt))
    else:
        measure(args, cfg, view, cases, prompt, name, task, mode, Path(out))


def summarize(run, names, modes, tasks):
    """Pool equally many calls per task, keeping per-task medians for inspection."""
    by_task = {}
    pooled = {name: {} for name in names}
    for task in tasks:
        entry = by_task[str(task)] = {}
        identity = None
        for name in names:
            values = entry[name] = {}
            for mode in modes:
                report = json.loads((run / f"task-{task}_{name}_{mode}.json").read_text())
                match = tuple(report[k] for k in ("prompt", "ids", "grid", "input_sha256"))
                rows = report["samples_ms"]
                if identity is None:
                    identity = match
                    entry.update(prompt=report["prompt"], tokens=report["tokens"])
                if match != identity or report["task"] != task or len(rows) != REPEAT:
                    raise ValueError(f"Task {task}: mismatched inputs, layout or sample count")
                for key in rows[0]:
                    field = "marked_cpu" if key == "cpu" and mode != "plain" else key
                    samples = [row[key] for row in rows]
                    values[field] = median(samples)
                    pooled[name].setdefault(field, []).extend(samples)
    p50 = {name: {k: median(v) for k, v in fields.items()} for name, fields in pooled.items()}
    lines = ["# RTX 5090 · LIBERO_PANDA", "",
             f"{len(tasks)} tasks, {len(tasks) * REPEAT} calls per scope. Pooled median in ms.", "",
             "| Time | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    for k in p50[names[0]]:
        lines.append(f"| {k} | " + " | ".join(f"{p50[n][k]:.4f}" for n in names) + " |")
    (run / "results.md").write_text("\n".join(lines) + "\n")
    return dict(input="held_frames", smoke=len(tasks) == 1, warmup=WARMUP, repeat=REPEAT,
                tasks=by_task, pooled_p50_ms=p50)


def flash_environment():
    # The toolkit's cuBLASLt 13.0 rejects FP8 NN on SM120. Only the FlashRT
    # worker needs the newer library. PyTorch keeps its own CUDA 12 libraries.
    from importlib.metadata import PackageNotFoundError, distribution
    env = os.environ.copy()
    try:
        lib = distribution("nvidia-cublas").locate_file("nvidia/cu13/lib")
    except PackageNotFoundError:
        return env
    if (lib / "libcublasLt.so.13").is_file():
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(lib), env.get("LD_LIBRARY_PATH")]))
    return env


def main():
    global WARMUP, REPEAT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--flashrt", type=Path)
    parser.add_argument("--graph-only", action="store_true", help="Run only paired PyTorch CUDA Graph")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--worker", nargs=4, help=argparse.SUPPRESS)
    args = parser.parse_args()
    tasks = TASKS[:1] if args.smoke else TASKS
    WARMUP, REPEAT = (4, 20) if args.smoke else (20, 200)
    if not args.graph_only and not args.flashrt:
        parser.error("Provide --flashrt or select --graph-only")
    if args.worker:
        return worker(args)
    # Validate both extension names without leaving a GPU context in the parent.
    probe = ("from pathlib import Path; import sys, torch; sys.path.insert(0, sys.argv[1]); "
             "from flash_rt import flash_rt_kernels as kernels, flash_rt_fa2 as fa2; "
             "assert all(Path(m.__file__).resolve().parent == Path(sys.argv[1]) / 'flash_rt' "
             "for m in (kernels, fa2))")
    py = [sys.executable, "-B"] + (["-S"] if sys.flags.no_site else [])
    if not args.graph_only:
        subprocess.run(py + ["-c", probe, str(args.flashrt)], check=True, env=flash_environment())
    run = args.run
    subprocess.run([os.environ["NVCC"], "-arch=sm_120", "-std=c++17", "-O3", "--shared",
                    "-Xcompiler", "-fPIC", str(HERE / "block_markers.cu"), "-o", run / "markers.so"],
                   check=True)
    names = [OURS, FLASH, GRAPH] if args.profile else [OURS, FLASH, EAGER, TRT, GRAPH]
    if args.graph_only:
        names = [GRAPH]
    modes = ["blocks"] if args.profile else ["plain", "marked"]

    def launch(name, task, mode, output):
        print(f"{output.name} ...", flush=True)
        py = [sys.executable, "-B", "-u"] + (["-S"] if sys.flags.no_site else [])
        subprocess.run(py + sys.argv + ["--worker", name, str(task), mode, str(output)], check=True,
                       env=flash_environment() if name == FLASH else None)

    if TRT in names:
        # One set of dynamic engines. Each fresh task worker captures its own action graph.
        target = run / "trt"
        target.mkdir()
        launch(TRT, tasks[0], "build", target)
    for task in tasks:
        for name in names[task % len(names):] + names[:task % len(names)]:
            for mode in modes if task % 2 == 0 else modes[::-1]:
                launch(name, task, mode, run / f"task-{task}_{name}_{mode}.json")
    result = summarize(run, names, modes, tasks)
    if not args.graph_only:
        result["flashrt"] = subprocess.check_output(
            ["git", "-C", args.flashrt, "rev-parse", "HEAD"], text=True).strip()
    (run / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
