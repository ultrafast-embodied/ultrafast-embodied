"""Set up and benchmark a single RTX 4090 or RTX 5090 from a clean checkout."""
import argparse
import hashlib
import json
import os
import platform
import re
import shutil
from statistics import median
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKOUT = ROOT.parents[1]
ISAAC = "c56f54128d92f743889b7e4cecfc1ceafd88739e"
COSMOS = "9ce19a195e423419c349abfc86fd07178b230561"
LIBERO_MODEL = ("GR00T-N1.7-LIBERO", "658540327860f93dd2cb9c1ed3e3b10fb792a0eb")
MODELS = dict.fromkeys(("4090", "5090"), LIBERO_MODEL)
FLASH_ATTN = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/"
    "flash_attn-2.8.3+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
    "#sha256=4e2f9e39313266b1544b68138b15b91ee6221eccf14f7902b7c6620351340810"
)
CALIBRATION = {
    "cond.npz": "51a7ae0d2f8093e38f5c2601b84dd85e8ab0cacf1350119634465a2b2a5e1f45",
    "ranges.npz": "9fa2548571d1f6c15c5d492f083a459dc46b77a8560290b8ffd439f9850c2c70",
}


def version(gpu):
    return ROOT / f"RTX-{gpu}"


def check_files():
    cfg = version("4090") / "config"
    expected = {f"calibration/{k}": v for k, v in CALIBRATION.items()}
    for line in (cfg / "frames.sha256").read_text().splitlines():
        digest, name = line.split()
        expected[name] = digest
    frames = {f"held_frames/t{i:02d}_i07_q{j:02d}.npz" for i in range(10) for j in (0, 8)}
    if not frames.issubset(expected) or len(expected) != 22:
        raise SystemExit("Expected two frames per LIBERO-10 task and two calibration tables")
    for name, digest in expected.items():
        if hashlib.sha256((cfg / name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Corrupt or missing data in {name}")
    cfg = version("5090") / "config"
    from rollouts import calibration_digest
    calibration_digest(cfg / "calibration_libero.json")
    print("Verified 20 fixed frames, both calibration archives and the RTX 5090 configuration.", flush=True)


def select_gpu(requested):
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise SystemExit("Inference requires Linux x86-64. Use --check for a CPU file check.")
    if not shutil.which("nvidia-smi"):
        raise SystemExit("Missing nvidia-smi. Check the NVIDIA driver.")
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name,driver_version", "--format=csv,noheader"],
        text=True).strip().splitlines()
    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    devices = [[x.strip() for x in row.split(",")] for row in rows]
    if visible is not None:
        devices = [d for d in devices if visible == d[0] or (visible.startswith("GPU-") and d[1].startswith(visible))]
    if len(devices) != 1:
        raise SystemExit("Select exactly one reserved GPU with CUDA_VISIBLE_DEVICES=<index or GPU UUID>.")
    index, uuid, name, driver = devices[0]
    match = re.search(r"\bRTX (4090|5090)$", name)
    if not match or requested not in ("auto", match[1]):
        raise SystemExit(f"Unsupported or mismatched GPU: {name} (requested {requested})")
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", index)
    return match[1], driver


def toolkit(gpu):
    cuda = os.getenv("CUDA_HOME")
    nvcc = str(Path(cuda) / "bin/nvcc") if cuda else shutil.which("nvcc")
    if not nvcc and Path("/usr/local/cuda/bin/nvcc").is_file():
        nvcc = "/usr/local/cuda/bin/nvcc"
    if not nvcc or not Path(nvcc).is_file():
        raise SystemExit("Set CUDA_HOME to a CUDA Toolkit with bin/nvcc.")
    cuda = Path(nvcc).resolve().parents[1]
    info = subprocess.check_output([nvcc, "--version"], text=True)
    release = re.search(r"release (\d+\.\d+), V([\d.]+)", info)
    if not release or (gpu == "5090" and release[1] != "13.0") or (gpu == "4090" and not release[1].startswith("12.")):
        raise SystemExit("Use CUDA Toolkit 12.x for RTX 4090 (tested with 12.4) or 13.0 for RTX 5090.")
    for tool in ("bash", "git", "g++", "sha256sum"):
        if not shutil.which(tool):
            raise SystemExit(f"Missing required tool: {tool}")
    os.environ.update(CUDA_HOME=str(cuda), NVCC=str(cuda / "bin/nvcc"))
    for key, prefix in [("PATH", f"{cuda}/bin"), ("LD_LIBRARY_PATH", f"{cuda}/lib64:{cuda}/lib")]:
        os.environ[key] = prefix + (":" + os.environ[key] if os.getenv(key) else "")
    return release[2]


def provision(args, gpu, nvcc):
    req = version(gpu) / "config/requirements.txt"
    extra = req.with_name("requirements-trt.txt") if args.benchmark_all and not args.graph_only else None
    comparison = args.benchmark_all or args.profile
    flash_deps = ["pybind11==3.1.0", "nvidia-cublas==13.4.3.11", "nvidia-cuda-nvrtc==13.0.88"]
    os.environ.pop("PYTHONPATH", None)
    os.environ.pop("PYTHONOPTIMIZE", None)
    os.environ.pop("GR00T_CALIBRATION", None)
    os.environ["PYTHONNOUSERSITE"] = "1"
    if args.python:
        py = str(args.python.absolute())
    else:
        os.environ.pop("GROOT_PACKAGES", None)
        deps = req.read_bytes()
        if args.graph_only:
            deps += b"pytorch-graph-with-flash-attn"
        elif comparison:
            deps += " ".join(flash_deps).encode()
        if extra:
            deps += extra.read_bytes()
        key = hashlib.sha256(deps + (nvcc + FLASH_ATTN).encode()).hexdigest()[:12]
        venv = args.cache / f"venv-{gpu}-{key}"
        py = str(venv / "bin/python")
        ready = venv / ".ready"
        if not ready.is_file():
            if args.offline:
                raise SystemExit("No cached environment. Pass --python PATH or run online once.")
            if not shutil.which("python3.12"):
                raise SystemExit("Install python3.12 with development headers and venv support.")
            subprocess.run(["python3.12", "-m", "venv", str(venv)], check=True)
            pip = [py, "-m", "pip", "install", "--disable-pip-version-check"]
            subprocess.run(pip + ["--index-url", "https://download.pytorch.org/whl/cu128",
                                  "torch==2.9.0+cu128", "torchvision==0.24.0+cu128"], check=True)
            subprocess.run(pip + ["wheel", "-r", str(req)], check=True)
            if extra:
                subprocess.run(pip + ["-r", str(extra)], check=True)
            if comparison and not args.graph_only:
                subprocess.run(pip + flash_deps, check=True)
            if gpu == "4090" or comparison:
                subprocess.run(pip + ["--no-deps", FLASH_ATTN], check=True)
            subprocess.run([py, "-m", "pip", "check"], check=True)
            ready.touch()
    if not Path(py).is_file():
        raise SystemExit("The selected Python interpreter does not exist.")
    return py


def environment(args, gpu, nvcc):
    py = provision(args, gpu, nvcc)
    os.environ["PATH"] = str(Path(py).parent) + ":" + os.environ["PATH"]
    os.environ.update(PYTHON=py, GROOT_PY=py)
    packages = os.getenv("GROOT_PACKAGES")
    if packages:
        os.environ["PYTHONPATH"] = packages
    cmd = [py, "-B"] + (["-S"] if packages else [])
    probe = (
        "import importlib.metadata as m, sys, json, torch\n"
        "assert sys.version_info[:2] == (3, 12), 'Python 3.12 required'\n"
        "assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == "
        + ("(8, 9)" if gpu == "4090" else "(12, 0)") + "\n"
        "print(json.dumps({k:m.version(k) for k in sys.argv[1:]}))"
    )
    modules = ["torch", "torchvision", "triton", "transformers", "numpy"]
    if gpu == "4090" or args.benchmark_all or args.profile:
        modules.append("flash-attn")
    if args.benchmark_all and not args.graph_only:
        modules += ["tensorrt-cu12", "onnx", "onnxscript"]
    versions = json.loads(subprocess.check_output(cmd + ["-c", probe, *modules], text=True))
    if versions["torch"] != "2.9.0+cu128" or versions["torchvision"] != "0.24.0+cu128":
        raise SystemExit("Expected torch 2.9.0+cu128 and torchvision 0.24.0+cu128.")
    if "flash-attn" in modules:
        subprocess.run(cmd + ["-c", "import torch, flash_attn, flash_attn_2_cuda"], check=True)
    if args.benchmark_all and not args.graph_only:
        subprocess.run(cmd + ["-c", "import torch, tensorrt, onnx, onnxscript"], check=True)
    return cmd, versions


def prepare_inputs(args, gpu, py, *, verified_isaac=None):
    isaac = verified_isaac or args.isaac or args.cache / f"Isaac-GR00T-{ISAAC[:10]}"
    if not verified_isaac and not args.isaac and not (isaac / "gr00t").is_dir() and not args.offline:
        git = ["git", "-C", str(isaac)]
        subprocess.run(["git", "init", "-q", str(isaac)], check=True)
        subprocess.run(git + ["sparse-checkout", "set", "gr00t"], check=True)
        subprocess.run(git + ["fetch", "--depth=1", "https://github.com/NVIDIA/Isaac-GR00T.git", ISAAC], check=True)
        subprocess.run(git + ["checkout", "--detach", "FETCH_HEAD"], check=True)
    if not (isaac / "gr00t/model/gr00t_n1d7/gr00t_n1d7.py").is_file():
        raise SystemExit("Missing Isaac-GR00T source. Supply --isaac PATH or run online once.")
    if not verified_isaac and subprocess.check_output(
            ["git", "-C", str(isaac), "rev-parse", "HEAD"], text=True).strip() != ISAAC:
        raise SystemExit(f"Expected Isaac-GR00T commit {ISAAC}")

    if args.benchmark_all and not args.graph_only:
        exporter = isaac / "scripts/deployment/trt/export_onnx_n1d7.py"
        if not exporter.is_file() and not args.isaac and not args.offline:
            subprocess.run(["git", "-C", isaac, "sparse-checkout", "add", "scripts/deployment"], check=True)
        if not exporter.is_file():
            raise SystemExit("The selected Isaac-GR00T checkout must include scripts/deployment/trt.")

    def snapshot(repo, revision, local, files):
        if local:
            return local
        # Use the Hub's content-addressed cache. Never store a token in the checkout.
        code = ("from huggingface_hub import snapshot_download; import sys; "
                "print(snapshot_download('nvidia/'+sys.argv[1],revision=sys.argv[2],"
                "allow_patterns=sys.argv[3:] or None,local_files_only=" + str(args.offline) + "))")
        try:
            path = subprocess.check_output(py + ["-c", code, repo, revision, *files], text=True)
        except subprocess.CalledProcessError:
            raise SystemExit(f"Cannot load nvidia/{repo}. Check model access, Hub login or local paths.")
        return Path(path.strip().splitlines()[-1])

    def names(manifest):
        path = version("4090") / "config" / manifest
        return [line.split()[1] for line in path.read_text().splitlines()]

    need_backbone = gpu == "4090" and (bool(args.baselines) or args.policy == "eager" or
                                       not (args.libero or args.verify_only))
    cosmos_files = names("cosmos.sha256")
    if need_backbone:
        cosmos_files += ["model.safetensors", "generation_config.json", "merges.txt", "vocab.json"]
    cosmos = snapshot("Cosmos-Reason2-2B", COSMOS, args.cosmos, cosmos_files if gpu == "4090" else [])
    if need_backbone:
        weights = cosmos / "model.safetensors"
        if not weights.is_file() or subprocess.check_output(["sha256sum", weights], text=True).split()[0] != (
                "fa5a6e6ef4fce40216b185cc48a3b24d31637ac3e2ba69c107ed1f389c1e6ede"):
            raise SystemExit("GR00T requires the pinned Cosmos-Reason2-2B model.safetensors.")
    files = names("weights.sha256")
    prefix = "libero_10/"
    checkpoint = snapshot(*MODELS[args.model_key], args.checkpoint, [prefix + name for name in files])
    if not args.checkpoint:
        checkpoint /= prefix
    for base, required in [(checkpoint, files), (cosmos, names("cosmos.sha256"))]:
        for name in required:
            if not (base / name).is_file():
                raise SystemExit(f"Missing {name} in {base}")
    if gpu == "5090":
        manifest = version("4090") / "config/weights.sha256"
        subprocess.run(["sha256sum", "--quiet", "-c", manifest], cwd=checkpoint, check=True)
        digest = subprocess.check_output(["sha256sum", cosmos / "model.safetensors"], text=True).split()[0]
        if digest != "fa5a6e6ef4fce40216b185cc48a3b24d31637ac3e2ba69c107ed1f389c1e6ede":
            raise SystemExit("Expected pinned Cosmos weights")
    os.environ.update(ISAAC=str(isaac), COSMOS=str(cosmos), CHECKPOINT=str(checkpoint),
                      GR00T_COSMOS_PATH=str(cosmos), GR00T_CHECKPOINT=str(checkpoint),
                      PYTHONPATH=os.pathsep.join(filter(None, [str(isaac), os.getenv("GROOT_PACKAGES")])),
                      HF_HUB_OFFLINE="1", NO_ALBUMENTATIONS_UPDATE="1", TOKENIZERS_PARALLELISM="false",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")


def run_4090(args, run, py):
    for key in ("SRC", "LIBERO_BUNDLE_ROOT", "SAVE_CHECKPOINT"):
        os.environ.pop(key, None)
    work, staged = run / "work", run / "release"
    os.environ.update(WORK=str(work), ASSETS=str(staged / "source code"), ROUNDS=str(args.rounds),
                      GROOT_VERIFY_ONLY="1" if args.verify_only else "0",
                      GROOT_EXCLUSIVE_GPU="1",
                      GROOT_CLOCK_POLICY="lock" if args.lock_clocks else "strict" if args.strict_clocks else "observe")
    if args.baselines == "official" or args.policy == "eager":
        root = version("4090")
        os.environ.update(ASSETS=str(root / "config"), OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                          OPENCV_FOR_THREADS_NUM="1")
        subprocess.run(["sha256sum", "--quiet", "-c", root / "config/weights.sha256"],
                       cwd=os.environ["CHECKPOINT"], check=True)
        # Isaac resolves its backbone relative to the working directory in offline mode.
        model = run / "nvidia/Cosmos-Reason2-2B"
        model.parent.mkdir()
        model.symlink_to(Path(os.environ["COSMOS"]).resolve(strict=True), target_is_directory=True)
        if args.setup_only or args.libero:
            return {"prepared": True, "variant": "gr00t_official"}
        cmd = py + ["-u", str(root / "tests/official.py"), "--tasks", *map(str, args.tasks),
                    "--rounds", str(0 if args.verify_only else args.rounds)]
        subprocess.run(cmd, cwd=run, check=True)
        return json.loads((run / "official.json").read_text())
    subprocess.run(py + [str(version("4090") / "scripts/stage.py"), str(staged)], check=True)
    if args.setup_only or args.libero:
        subprocess.run(["bash", staged / "scripts/prepare.sh"], check=True)
        subprocess.run(["bash", staged / "source code/build.sh"], check=True)
        return {"prepared": True}
    subprocess.run(["bash", str(staged / "run.sh")], check=True)
    report, = (work / "runs").glob("*/report.json")
    raw = json.loads(report.read_text())
    gates = [g for task in raw["tasks"] for g in task["gates"]]
    if not raw["passed"] or len(gates) != 20 or not all(g["passed"] for g in gates):
        raise SystemExit("Incomplete or failed frame checks")
    shutil.copyfile(report, run / "measurements.json")
    checks = dict(frames_passed=len(gates), pooled=raw["pooled"]["passed"], seed=raw["seed"],
                  worst_frame={k: max(g["free"][k] for g in gates) for k in
                               ("relative_action", "max_action", "action_rmse")},
                  input="held_frames", passed=True)
    if args.verify_only:
        return checks
    results = {}
    if raw["timing_order"] != ["original_gr00t", "4090_best"] or not raw["clocks"]:
        raise SystemExit("Missing ordered GR00T timing data")
    for key in raw["timing_order"]:
        s = raw["summary"][key]
        if s["n"] != 20 * args.rounds:
            raise SystemExit(f"Expected {20 * args.rounds} measured calls per implementation")
        results[key] = dict(n=s["n"], p50_ms=s["median"][0], p95_ms=s["p95"][0],
                            model_p50_ms=s["median"][1], model_p95_ms=s["p95"][1])
    from results import timing_actions
    limits = json.loads((version("4090") / "tests/limits.json").read_text())
    return dict(checks, timing_actions=timing_actions(raw["tasks"], limits),
                latency=results, speedup={"original_gr00t": raw["speedups"]["original_gr00t"][0]},
                timing_order=raw["timing_order"], timing_threads=raw["timing_threads"],
                timing_seeds=[seed for task in raw["tasks"] for seed in task["timing"]["seeds"]],
                warmups_per_frame=raw["warmups"], calls_per_frame=args.rounds,
                clocks_mhz=raw["clocks"], clock_policy=raw["clock_policy"],
                clock_in_range=raw["clock_in_range"])


def run_5090(args, run, py, *, build=True):
    if build and args.policy != "eager" and not args.graph_only:
        subprocess.run(["bash", str(version("5090") / "scripts/build.sh")], check=True)
    if args.setup_only or args.libero:
        return {"prepared": True}
    if args.benchmark_all or args.profile:
        command = py + [str(version("5090") / "tests/compare.py"), "--run", str(run)]
        if args.graph_only:
            command.append("--graph-only")
        else:
            compiled = args.flashrt / "flash_rt"
            if not all(any(compiled.glob(name + "*.so")) for name in ("flash_rt_kernels", "flash_rt_fa2")):
                subprocess.run(["bash", version("5090") / "scripts/build_flashrt.sh", args.flashrt], check=True)
            command += ["--flashrt", str(args.flashrt)]
        if args.profile:
            command.append("--profile")
        if args.smoke:
            command.append("--smoke")
        subprocess.run(command, check=True)
        return json.loads((run / "comparison.json").read_text())
    trials, failures = {}, []
    samples = {"eager_bf16": [], "5090_best": []}
    for task in range(1 if args.smoke else 10):
        target = run / f"measurements-{task}.json"
        command = py + [str(version("5090") / "tests/e2e.py"), "--task", str(task),
                        "--output", str(target)]
        if args.verify_only:
            command.append("--verify-only")
        status = subprocess.run(command)
        # A numerical failure still produces a complete report. Collect all tasks.
        if status.returncode not in (0, 2) or not target.is_file():
            status.check_returncode()
        trial = json.loads(target.read_text())
        passed = all(c["passed"] for c in trial["checks"])
        if (len(trial["frames"]) != 2 or len(trial["checks"]) != 2 or trial["task"] != task or trial["passed"] != passed
                or passed != (status.returncode == 0)):
            raise SystemExit(f"Inconsistent comparison report for task {task}")
        failures.extend(dict(task=task, frame=frame, **check)
                        for frame, check in zip(trial["frames"], trial["checks"])
                        if not check["passed"])
        rows = trial.pop("samples_ms")
        if not args.verify_only:
            for name in samples:
                if len(rows[name]) != trial["repeat"]:
                    raise SystemExit("Incomplete RTX 5090 timing")
                samples[name].extend(rows[name])
        trials[str(task)] = trial
    result = dict(prompts=trials, passed=not failures, input="held_frames",
                  frames_checked=2 * len(trials), frames_passed=2 * len(trials) - len(failures),
                  failures=failures)
    if not args.verify_only:
        p50 = {name: median(values) for name, values in samples.items()}
        result.update(pooled_p50_ms=p50, speedup=p50["eager_bf16"] / p50["5090_best"])
    return result


def configure_run(args, parser, gpu):
    if args.profile or args.benchmark_all:
        if gpu != "5090" or args.libero:
            parser.error("--benchmark-all and --profile require RTX 5090 timing mode")
        if args.graph_only and args.flashrt:
            parser.error("--graph-only does not use --flashrt")
        if not args.graph_only:
            if not args.flashrt or not (args.flashrt / "flash_rt").is_dir():
                parser.error("Supply the pinned FlashRT checkout with --flashrt PATH")
            revision = subprocess.check_output(["git", "-C", args.flashrt, "rev-parse", "HEAD"], text=True)
            if revision.strip() != "f0653da8ed18505d2bd2177c78f9eac6cb6626ee":
                parser.error("Use FlashRT f0653da8 (see RTX-5090/scripts/build_flashrt.sh)")
    elif args.graph_only:
        parser.error("--graph-only requires --benchmark-all or --profile")
    elif args.flashrt:
        parser.error("--flashrt applies only to --benchmark-all and --profile")
    official = args.baselines == "official"
    if official and gpu != "4090":
        parser.error("--baselines official requires an RTX 4090")
    if args.tasks and len(set(args.tasks)) != len(args.tasks):
        parser.error("Duplicate task ID")
    if (args.strict_clocks or args.lock_clocks) and (
            gpu != "4090" or args.setup_only or args.verify_only or args.libero):
        parser.error("Clock options apply only to RTX 4090 timing")
    if args.rounds is not None and (gpu != "4090" or args.libero or args.verify_only or args.setup_only
                                    or args.rounds < 2 or args.rounds % 2):
        parser.error("--rounds requires an even number >= 2 for RTX 4090 timing")
    if args.real_inputs and (gpu != "5090" or args.libero or args.setup_only):
        parser.error("--real-inputs applies only to RTX 5090 numerical checks or timing")
    if not args.libero and any((args.tasks is not None and not official, args.episodes is not None,
                                args.policy, args.calibration, args.data_root)):
        parser.error("Simulator options require --libero")
    if args.libero:
        if args.verify_only:
            parser.error("Use --verify-only separately from --libero")
        if official:
            if args.policy not in (None, "eager"):
                parser.error("GR00T Official only supports the eager policy")
            args.policy = "eager"
        if args.episodes is not None and not 1 <= args.episodes <= 50:
            parser.error("Choose between 1 and 50 episodes per task")
        if args.policy == "base" and gpu != "4090":
            parser.error("The BF16 graph baseline applies to RTX 4090 only")
        if args.calibration and gpu != "5090":
            parser.error("External calibration applies to RTX 5090 only")
        if args.policy == "eager" and args.calibration:
            parser.error("The eager reference does not use calibration")
        if gpu == "5090" and args.policy != "eager":
            args.calibration = args.calibration or version("5090") / "config/calibration_libero.json"
            from rollouts import calibration_digest
            calibration_digest(args.calibration)
    args.tasks = args.tasks or list(range(10))
    args.episodes = args.episodes or 50
    args.policy = args.policy or "best"
    args.rounds = args.rounds or 100
    args.data_root = args.data_root or Path.home() / ".cache/lento-ultrafast"
    args.model_key = gpu


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", choices=("auto", "4090", "5090"), default="auto")
    parser.add_argument("--baselines", choices=("official", "all", "tensorrt", "flashrt", "apxinf"),
                        help="all: 4090 vendor baselines or 5090 five-way comparison and block profiles. "
                             "Named baselines are 4090-only.")
    parser.add_argument("--resume", type=Path, help="resume an interrupted RTX 4090 vendor baseline run")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--check", action="store_true", help="verify bundled data only, no GPU or downloads")
    stage.add_argument("--setup-only", action="store_true", help="prepare inputs and build, skip inference")
    stage.add_argument("--verify-only", action="store_true", help="compare decoded actions without timing")
    stage.add_argument("--benchmark-all", action="store_true", help="5090 five-way request and GPU model timing")
    parser.add_argument("--graph-only", action="store_true", help="restrict 5090 comparison or profile to PyTorch CUDA Graph")
    stage.add_argument("--profile", action="store_true", help="5090 PyTorch Graph, FlashRT and optimized runtime block timing")
    parser.add_argument("--smoke", action="store_true", help="short task 0 run with --baselines all or 5090 comparison/profile")
    parser.add_argument("--flashrt", type=Path, help="FlashRT f0653da8 checkout with CUTLASS")
    parser.add_argument("--rounds", type=int, help="4090 timed calls per frame and scope (default 100)")
    parser.add_argument("--real-inputs", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--libero", action="store_true", help="simulate LIBERO-10 with fine-tuned weights")
    parser.add_argument("--tasks", nargs="+", type=int, choices=range(10), help="LIBERO task IDs (default all)")
    parser.add_argument("--episodes", type=int, help="initial states per task, starting at 0 (default 50)")
    parser.add_argument("--policy", choices=("best", "base", "eager"), help="LIBERO policy (base = 4090 graph, eager = official)")
    parser.add_argument("--calibration", type=Path, help="5090 LIBERO calibration JSON for the fine-tuned model")
    parser.add_argument("--data-root", type=Path, help="directory containing the pinned LIBERO checkout")
    clocks = parser.add_mutually_exclusive_group()
    clocks.add_argument("--strict-clocks", action="store_true", help="require 2520 MHz without setting clocks")
    clocks.add_argument("--lock-clocks", action="store_true",
                        help="temporarily lock an exclusively reserved RTX 4090 to 2520 MHz using nvidia-smi")
    parser.add_argument("--offline", action="store_true", help="require cached or explicitly supplied inputs")
    parser.add_argument("--python", type=Path, help="reuse a prepared Python 3.12 interpreter")
    parser.add_argument("--isaac", type=Path, help="local pinned Isaac-GR00T checkout")
    parser.add_argument("--checkpoint", type=Path, help="local checkpoint directory containing config.json")
    parser.add_argument("--cosmos", type=Path, help="local Cosmos-Reason2-2B directory")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/gr00t-libero")
    return parser.parse_args(argv)


def baseline_runner(args, parser, gpu):
    """Select the comparison suite without importing the other GPU's dependencies."""
    if args.baselines in (None, "official"):
        return None
    if gpu == "5090":
        if args.baselines != "all":
            parser.error("Named baselines require RTX 4090. Use --baselines all on RTX 5090.")
        if args.resume or args.rounds is not None or args.strict_clocks or args.lock_clocks:
            parser.error("--resume, --rounds and clock options are 4090-only")
        if args.policy or args.real_inputs:
            parser.error("The 5090 suite uses bundled observations and the best simulator policy")
        if args.setup_only and (args.tasks or args.episodes is not None):
            parser.error("No task selection for --setup-only")
        if args.check:
            return None
        if args.verify_only:
            print("Checking 5090_best against BF16 Eager only. No five-way timing.", flush=True)
            return None
        if args.smoke and args.libero:
            args.tasks = args.tasks or [0]
            args.episodes = 1
        if args.libero and args.data_root is None:
            args.data_root = args.cache / "sim-data"
        from _suite_5090 import run
        return run

    if args.smoke:
        if args.tasks:
            parser.error("Use --tasks or --smoke, not both")
        args.tasks, args.rounds = [0], 10
        if args.libero:
            args.episodes = 1
    sys.path.insert(0, str(version("4090") / "baselines"))
    import launch
    launch.configure(args, parser)
    return launch.run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    args = parse_args(argv)
    if args.baselines and (args.benchmark_all or args.profile or args.flashrt or args.graph_only):
        parser.error("Use --baselines separately from the manual 5090 comparison options")
    if args.smoke and not (args.benchmark_all or args.profile or args.baselines == "all"):
        parser.error("--smoke requires --baselines all, --benchmark-all or --profile")
    if args.smoke and (args.check or args.setup_only or args.verify_only or
                       args.rounds is not None or args.episodes is not None):
        parser.error("--smoke is a short timing run with fixed sample counts")
    if args.baselines == "official" and args.gpu == "5090":
        parser.error("--baselines official requires an RTX 4090")
    if args.resume and (args.baselines in (None, "official") or args.setup_only or args.check):
        parser.error("--resume needs a vendor baseline measurement run")
    if args.baselines == "all":
        if args.verify_only and args.libero:
            parser.error("Run --verify-only separately from --libero")
        if args.tasks and len(set(args.tasks)) != len(args.tasks):
            parser.error("Duplicate task ID")
        if args.rounds is not None and args.rounds < 1:
            parser.error("Choose a positive number of timed calls")
        if args.episodes is not None and (not args.libero or not 1 <= args.episodes <= 50):
            parser.error("Use 1 to 50 episodes with --libero")
    check_files()
    # A CPU-only check must never select or probe a device.
    gpu, driver = args.gpu, None
    if gpu == "auto" and args.baselines == "all" and not args.check:
        gpu, driver = select_gpu(gpu)
    runner = baseline_runner(args, parser, gpu)
    if args.check:
        if any((args.libero, args.real_inputs, args.strict_clocks, args.lock_clocks, args.rounds is not None,
                args.calibration, args.policy, args.tasks, args.episodes is not None, args.data_root)):
            parser.error("--check only validates the bundled files")
        return
    # Keep the venv interpreter path. Resolving its symlink selects the base Python.
    if args.python:
        args.python = args.python.expanduser().absolute()
    for key in ("cache", "isaac", "checkpoint", "cosmos", "data_root", "calibration", "flashrt"):
        if getattr(args, key):
            setattr(args, key, getattr(args, key).expanduser().resolve())
    if args.cache.is_relative_to(CHECKOUT):
        raise SystemExit("Use a cache directory outside this checkout.")
    if driver is None:
        gpu, driver = select_gpu(args.gpu)
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    if runner:
        if gpu == "5090":
            if args.baselines != "all":
                parser.error("Named baselines require RTX 4090")
            configure_run(args, parser, gpu)
        runner(args, sys.modules[__name__], driver)
        return
    configure_run(args, parser, gpu)
    nvcc = toolkit(gpu)
    args.cache.mkdir(parents=True, exist_ok=True)
    py, packages = environment(args, gpu, nvcc)
    prepare_inputs(args, gpu, py)
    run = Path(tempfile.mkdtemp(prefix=f"{gpu}-", dir=args.cache))
    print(f"Run directory: {run}", flush=True)
    result = run_4090(args, run, py) if gpu == "4090" else run_5090(args, run, py)
    if args.libero:
        from rollouts import run_tasks
        result = run_tasks(args, gpu, py, run)
    mode = ("setup" if args.setup_only else "libero" if args.libero else
            "profile" if args.profile else "five_way" if args.benchmark_all else
            "verify" if args.verify_only else "benchmark")
    if args.graph_only:
        mode = "graph_profile" if args.profile else "graph_benchmark"
    revision = "exported source"
    if (CHECKOUT / ".git").exists():
        head = subprocess.run(["git", "-C", CHECKOUT, "rev-parse", "--verify", "HEAD"],
                              capture_output=True, text=True)
        if head.returncode == 0:
            revision = head.stdout.strip()
    model, model_revision = MODELS[args.model_key]
    result.update(mode=mode, revision=revision,
                  gpu=f"RTX {gpu}", driver=driver, nvcc=nvcc, packages=packages, isaac=ISAAC,
                  model=model, model_revision=model_revision, cosmos_revision=COSMOS)
    summary = json.dumps(result, indent=2, allow_nan=False)
    (run / "summary.json").write_text(summary + "\n")
    if not (args.setup_only or args.benchmark_all or args.profile):
        from results import markdown
        (run / "results.md").write_text(markdown(result))
    print(summary, flush=True)
    label = {"setup": "PREPARED", "libero": "COMPLETED"}.get(mode, "PASS")
    if result.get("timing_actions", {}).get("failures"):
        label = "WARNING - validation passed but some timing-seed actions exceed limits"
    if gpu == "5090" and result.get("failures"):
        if args.verify_only:
            raise SystemExit(f"Action checks failed. See {run / 'summary.json'}")
        label = "WARNING - decoded actions outside tolerance"
    print(f"{label}: {run / 'summary.json'}")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(f"Setup or benchmark failed (exit {error.returncode}). See output above.") from None
