"""Run vLLM and RUA in pairs on the same case and stop at the first failure."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"


def metrics(run, stack):
    ev = run / "evaluation"
    outcome = json.loads((ev / "checked.json").read_text())
    profile = json.loads((ev / "profile/summary.json").read_text())
    case = dict(suite="libero_10", task=int(os.environ["TASK"]), seed=int(os.environ["SEED"]))
    if (profile["outcome"] != outcome or outcome["task"] != case or outcome["stack"] != stack
            or outcome["planner_error"] or not all(outcome[k] for k in
            ("success", "environment_success", "valid", "eligible_for_aggregation"))):
        raise ValueError(f"Invalid or unsuccessful {stack} episode in {ev}")
    stop = outcome["stop_info"]
    if (not stop["execution_certain"] or not stop["result_delivery_complete"]
            or not stop["cleanup_complete"] or stop["process_interrupted"]):
        raise ValueError(f"Incomplete or uncertain execution in {ev}")
    sample = profile["first5"]
    model = sample["model"]
    if (len(sample["indices"]) != 5 or sample["raw"]["n"] != 5
            or not model["requests"] == model["matched"] > 0):
        raise ValueError(f"Incomplete first five replans in {ev}")
    values = {"Action gap including capture": sample["raw"]["mean"],
              "Planner prefill": model["prefill_ms"]["mean"],
              "Planner decode": model["decode_ms"]["mean"]}
    if not all(math.isfinite(value) and value > 0 for value in values.values()):
        raise ValueError("Invalid timings")
    return values


def episode(vllm, wait):
    argv = ["bash", "scripts/run.sh"]
    if os.environ.get("LENTO_OBSERVER_PROTOCOL") == "legacy":
        argv.append("--legacy")
    if vllm:
        argv.append("--vllm")
    if wait:
        argv.append("--wait")
    run = None
    with subprocess.Popen(argv, cwd=ROOT, stdout=subprocess.PIPE, text=True) as child:
        for line in child.stdout:
            print(line, end="", flush=True)
            if run is None and line.startswith("Run directory "):
                run = Path(line.removeprefix("Run directory ").strip())
        if child.wait():
            raise SystemExit(child.returncode)
    if run is None or run.parent != RUNS or (run / "exit.status").read_text().strip() != "0":
        raise RuntimeError(f"Missing completed run for {argv}")
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--verify-vllm", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.verify_vllm:
        print("Verified vLLM episode", metrics(args.verify_vllm, "lento"))
        return
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.repeat == 1:
        compare_pair(args.wait)
        return

    RUNS.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(dir=RUNS, prefix="series-"))
    print("Series directory", folder, flush=True)
    pairs = []
    for i in range(args.repeat):
        print(f"Pair {i + 1}/{args.repeat}", flush=True)
        dest, record = compare_pair(args.wait)
        if pairs and record["revision"] != pairs[0]["revision"]:
            raise ValueError("Revision changed between pairs")
        pairs.append(record)
        with (folder / "pairs.txt").open("a") as log:
            print(dest.name, file=log)
    rows = {}
    for key in pairs[0]["metrics"]:
        vllm, rua = (mean(rec["metrics"][key][backend] for rec in pairs)
                     for backend in ("vllm_ms", "rua_ms"))
        rows[key] = dict(vllm_ms=vllm, rua_ms=rua, speedup=vllm / rua)
    info = {k: pairs[0][k] for k in ("task", "seed", "protocol", "revision")}
    info.update(pairs=pairs, metrics=rows)
    write_results(folder, info, "summary.json", f"{len(pairs)} pairs")


def compare_pair(wait):
    stock = episode(True, wait)
    fast = episode(False, wait)
    for name in ("revision", "a800.yaml", "build.json"):
        if (stock / name).read_bytes() != (fast / name).read_bytes():
            raise ValueError(f"{name} changed between runs")
    protocol = os.environ.get("LENTO_OBSERVER_PROTOCOL", "step-v1")
    if protocol == "step-v1":
        for name in ("observer.sha256", "protocol.json"):
            if (stock / "evaluation" / name).read_bytes() != (fast / "evaluation" / name).read_bytes():
                raise ValueError(f"{name} changed between runs")
    left, right = metrics(stock, "lento"), metrics(fast, "lento-integrated")
    dest = Path(tempfile.mkdtemp(dir=RUNS, prefix="comparison-"))
    print("Comparison directory", dest, flush=True)
    # Also check the concrete commands, prompts, input policy and launcher hashes.
    subprocess.run(["bash", "-ec", 'source scripts/env.sh; exec python -B '
                    'benchmarks/official/profiling/compare.py "$@"', "compare",
                    stock, fast, dest], cwd=ROOT, check=True)
    revision = (stock / "revision").read_text().strip()
    rows = {key: dict(vllm_ms=value, rua_ms=right[key], speedup=value / right[key])
            for key, value in left.items()}
    info = dict(task=int(os.environ["TASK"]), seed=int(os.environ["SEED"]),
                revision=revision, protocol=protocol, vllm=stock.name, rua=fast.name, metrics=rows)
    write_results(dest, info, "paired.json", "one successful episode per backend")
    return dest, info


def write_results(dest, info, filename, description):
    title = f"**LIBERO-10 · task {info['task']} · seed {info['seed']}** · `{info['revision'][:12]}`"
    lines = [title + f" · {info['protocol']}", "", f"First five replans · {description}.", "",
             "| Metric | vLLM (ms) | RUA (ms) | Speedup |", "|---|---:|---:|---:|"]
    for key, row in info["metrics"].items():
        lines.append(f"| {key} | {row['vllm_ms']:,.2f} | {row['rua_ms']:,.2f} | {row['speedup']:.2f}× |")
    (dest / filename).write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    table = "\n".join(lines) + "\n"
    (dest / "results.md").write_text(table)
    print(table)


if __name__ == "__main__":
    main()
