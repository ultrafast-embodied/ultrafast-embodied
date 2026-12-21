"""Optional RTX 4090 baseline path for the shared quick start."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import prepare
from prepare import CONFIG, HERE, METHODS
from sources import source_path


def configure(args, parser):
    if args.gpu == "5090" or any(
        (args.policy, args.data_root, args.isaac, args.real_inputs, args.calibration)
    ):
        parser.error("Use --baselines with RTX 4090 and the bundled source pins.")
    prepare.validate_data()
    if args.check:
        return
    if (args.verify_only or args.setup_only) and (
        args.rounds is not None or args.strict_clocks or args.lock_clocks
    ):
        parser.error("Timing flags require a measurement run.")
    if args.setup_only and (args.tasks or args.episodes is not None):
        parser.error("No task selection for --setup-only.")
    if args.verify_only and args.libero:
        parser.error("Run numerical verification separately from LIBERO.")
    if args.tasks and len(set(args.tasks)) != len(args.tasks):
        parser.error("Duplicate task ID.")
    if args.episodes is not None and (not args.libero or not 1 <= args.episodes <= 50):
        parser.error("Use 1 to 50 episodes with --libero.")
    if args.rounds is not None and args.rounds < 1:
        parser.error("Choose a positive number of timed calls.")
    args.methods = list(METHODS) if args.baselines == "all" else [args.baselines]
    args.tasks = args.tasks or list(range(10))
    args.episodes = args.episodes or 50
    args.rounds = args.rounds or 100
    args.model_key = "4090"


def run(args, api, driver):
    nvcc = api.toolkit("4090")
    if not nvcc.startswith("12.8."):
        raise SystemExit("Use CUDA Toolkit 12.8 for native RTX 4090 baselines.")
    tools = ["gcc", "curl"]
    if "apxinf" in args.methods:
        tools.extend(["cargo", "rustc"])
    for tool in tools:
        if not shutil.which(tool):
            raise SystemExit(f"Missing {tool}. See RTX-4090/baselines/README.md.")
    args.cache.mkdir(parents=True, exist_ok=True)
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("PIP_NO_CACHE_DIR", "1")
    if os.getenv("GROOT_PACKAGES") and args.python:
        raise SystemExit("Use a Python 3.12 venv without GROOT_PACKAGES for native baselines.")
    py, packages = api.environment(args, "4090", nvcc)
    pins = prepare.sources(args, py)
    api.prepare_inputs(args, "4090", py, verified_isaac=source_path(args.cache, "reference"))
    for var, filename in [("CHECKPOINT", "weights.sha256"), ("COSMOS", "cosmos.sha256")]:
        subprocess.run(["sha256sum", "--quiet", "-c", CONFIG / filename], cwd=os.environ[var], check=True)
    for name, expected in {
        "generation_config.json": "1e241830b48b397cb0900101421df5450baddc7adf01e5fc86b5615865f3bae4",
        "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
        "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    }.items():
        path = Path(os.environ["COSMOS"]) / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Expected {name} from the pinned Cosmos snapshot.")
    clocks = "lock" if args.lock_clocks else "strict" if args.strict_clocks else "observe"
    revision = subprocess.run(
        ["git", "-C", api.CHECKOUT, "rev-parse", "HEAD"], capture_output=True, text=True
    )
    digest = hashlib.sha256()
    for path in [
        *sorted(p for p in HERE.rglob("*") if p.suffix in (".py", ".sh", ".c")),
        HERE.parent / "tests/bench.py",
        CONFIG / "sim-requirements.txt",
        CONFIG / "calibration/baselines/manifest.json",
        HERE.parent / "tests/limits.json",
    ]:
        digest.update(path.read_bytes())
    settings = dict(
        methods=args.methods,
        tasks=args.tasks,
        mode="setup" if args.setup_only else "verify" if args.verify_only else "benchmark",
        rounds=None if args.verify_only or args.setup_only else args.rounds,
        episodes=args.episodes if args.libero else 0,
        clocks=clocks,
        driver=driver,
        nvcc=nvcc,
        packages=packages,
        sources=pins,
        revision=revision.stdout.strip() or "exported source",
        scripts=digest.hexdigest(),
        gpu="RTX 4090",
        model_revision=api.MODELS["4090"][1],
        cosmos_revision=api.COSMOS,
    )
    if args.resume:
        work = args.resume.expanduser().resolve()
        if (
            work.parent != args.cache
            or not work.name.startswith("4090-baselines-")
            or json.loads((work / "settings.json").read_text()) != settings
        ):
            raise SystemExit("Resume requires the same run directory, options, sources and environment.")
    else:
        work = Path(tempfile.mkdtemp(prefix="4090-baselines-", dir=args.cache))
        (work / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print("Run directory:", work, flush=True)
    prepare.inputs(work)
    if args.libero:
        prepare.simulate(args, py, work)
    for method in args.methods:
        prepare.build(args, py, work, method, driver, nvcc)
    if args.setup_only:
        print("PREPARED:", work / "settings.json", flush=True)
        return
    subprocess.run(py + [str(HERE / "measure.py"), str(work)], check=True, cwd=work)
