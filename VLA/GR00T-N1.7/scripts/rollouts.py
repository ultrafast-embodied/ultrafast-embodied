"""Run one independent simulator process per task, without a queue or clock changes."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CHECKOUT = ROOT.parents[1]
SIM = ROOT / "RTX-4090/config/sim-requirements.txt"


def calibration_digest(path):
    table = ROOT / "RTX-5090/config/calibration_libero.json"
    raw = path.read_bytes()
    if hashlib.sha256(table.read_bytes()).hexdigest() != "418cc42eec6d7d6847c8a1743402d248a41822a6cbf17b166783be430303fe27":
        raise ValueError("Bundled LIBERO calibration hash mismatch")
    base = json.loads(table.read_bytes())
    data = json.loads(raw)
    if data.get("sample_count") != 96:
        raise ValueError("Expected a 96-sample LIBERO calibration")
    for section in ("activation_scales", "cross_globals"):
        values = data[section]
        if values.keys() != base[section].keys() or not all(
                math.isfinite(x) and x > 0 for x in values.values()):
            raise ValueError(f"Invalid {section} for the RTX 5090 recipe")
    return hashlib.sha256(raw).hexdigest()


def simulator(args, gpu, py, *, verified_repo=None):
    if verified_repo is None:
        prepare = [sys.executable, "-I", "-B", str(CHECKOUT / "scripts/prepare_data.py"),
                   "libero", "--root", str(args.data_root)]
        subprocess.run(prepare + (["--offline"] if args.offline else []), check=True)
    constraints = ROOT / f"RTX-{gpu}/config/requirements.txt"
    key = hashlib.sha256(SIM.read_bytes() + constraints.read_bytes()).hexdigest()[:12]
    deps = args.cache / f"sim-{gpu}-{key}"
    if not (deps / ".ready").is_file():
        if args.offline:
            raise SystemExit("Missing simulator dependencies. Run --libero --setup-only online once.")
        with tempfile.TemporaryDirectory(dir=args.cache) as tmp:
            target = Path(tmp) / "deps"
            subprocess.run([py[0], "-I", "-m", "pip", "install", "--target", str(target),
                            "-c", str(constraints), "-r", str(SIM)], check=True)
            (target / ".ready").touch()
            target.rename(deps)
    repo = verified_repo or args.data_root / "LIBERO"
    os.environ.update(LIBERO_REPO=str(repo), LIBERO_DATA=str(repo / "libero/libero"),
                      LIBERO_EXTRA=str(deps), PYNPUT_BACKEND="dummy", OPENCV_FOR_THREADS_NUM="1")
    if verified_repo:
        return verified_repo.name.removeprefix("libero-")
    revision = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True)
    return revision.strip()


def run_tasks(args, gpu, py, run):
    revision = simulator(args, gpu, py)
    work = run / "work"
    work.mkdir(exist_ok=True)
    official = gpu == "4090" and args.policy == "eager"
    if official:
        source = ROOT / "RTX-4090/config"
        paths = [ROOT / "RTX-4090/tests"]
        program = paths[0] / "libero10.py"
    elif gpu == "4090":
        source = run / "release/source code"
        paths = [source]
        program = source / "tests/libero10.py"
    else:
        source = ROOT / "RTX-5090"
        paths = [source / "tests", source / "src"]
        program = ROOT / "RTX-4090/tests/libero10.py"
    os.environ.update(WORK=str(work), ASSETS=str(source),
                      PYTHONPATH=os.pathsep.join([*map(str, paths), os.environ["PYTHONPATH"]]))
    variant = {"best": f"{gpu}_best", "base": "base",
               "eager": "gr00t_official" if official else "5090_eager"}[args.policy]
    result = dict(variant=variant, suite="libero_10", libero_revision=revision,
                  chunk=8, max_steps=520, seed=20261212)
    if args.calibration:
        result["calibration_sha256"] = calibration_digest(args.calibration)
        os.environ["GR00T_CALIBRATION"] = str(args.calibration)
    if args.setup_only:
        return dict(result, prepared=True)
    folder = run / "libero10"
    folder.mkdir()
    counts = {}
    for task in args.tasks:
        output = folder / f"task-{task}.json"
        # Both GPU test directories contain bench.py. Use only the selected policy on PYTHONPATH.
        subprocess.run(py + ["-P", "-u", str(program), "--variant", variant, "--tasks", str(task),
                             "--episodes", str(args.episodes), "--chunk", "8", "--max-steps", "520",
                             "--out", str(output)], cwd=run if official else None, check=True)
        record = json.loads(output.read_text())
        rows = record["episodes"]
        if (record["variant"] != variant or len(rows) != args.episodes or
                record["chunk"] != 8 or record["max_steps"] != 520 or
                any(row["task"] != task or row["episode"] != i or type(row["success"]) is not bool
                    or not 0 < row["steps"] <= 520 or row["calls"] != (row["steps"] + 7) // 8
                    or row["seed"] != result["seed"] + 100 * task + i for i, row in enumerate(rows))):
            raise ValueError(f"Incomplete or inconsistent trial records in {output.name}")
        counts[str(task)] = sum(row["success"] for row in rows)
    subprocess.run([sys.executable, "-I", "-B", ROOT / "RTX-4090/scripts/aggregate.py", folder], check=True)
    total = len(counts) * args.episodes
    successes = sum(counts.values())
    return dict(result, complete=True, full_suite=total == 500, total=total,
                episodes_per_task=args.episodes, successes_by_task=counts,
                successes=successes, success_rate=successes / total)
