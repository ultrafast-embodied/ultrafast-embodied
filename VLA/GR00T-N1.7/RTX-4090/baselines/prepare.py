"""Prepare the selected native runtimes in the user's cache, never in the checkout."""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from sources import SOURCES, source_path

HERE = Path(__file__).resolve().parent
GPU = HERE.parent
CONFIG = GPU / "config"
CAL = CONFIG / "calibration/baselines"
METHODS = ("tensorrt", "flashrt", "apxinf")
EXTRAS = {
    "tensorrt": (
        "trt-deps",
        [
            "onnx==1.20.1",
            "onnxscript==0.7.0",
            "onnx-ir==0.2.1",
            "ml_dtypes==0.5.4",
            "tensorrt-cu12==10.15.1.29",
            "tensorrt-cu12-bindings==10.15.1.29",
            "tensorrt-cu12-libs==10.15.1.29",
        ],
    ),
    "flashrt": ("flash-deps", ["cmake==3.31.6", "pybind11==2.13.6"]),
}


def validate_data():
    manifest = json.loads((CAL / "manifest.json").read_text())
    names = {
        f"t{task:02}_s{901001 + 1009 * task + 17 * rep}_q{q:02}.npz"
        for task in range(10)
        for rep in range(2)
        for q in (0, 4, 12, 20)
    }
    if names != set(manifest["sha256"]) or names != {p.name for p in CAL.glob("*.npz")}:
        raise SystemExit("Expected 80 distinct LIBERO calibration files.")
    for name in names:
        if hashlib.sha256((CAL / name).read_bytes()).hexdigest() != manifest["sha256"][name]:
            raise SystemExit(f"Bad calibration input: {name}")
    print("Verified all 80 procedural calibration frames.", flush=True)


def link(dst, src):
    dst.parent.mkdir(parents=True, exist_ok=True)
    src = Path(src).resolve(strict=True)
    if dst.is_symlink() and dst.resolve() == src:
        return
    if dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src, target_is_directory=True)


def inputs(work):
    link(work / "checkpoint", os.environ["CHECKPOINT"])
    link(work / "nvidia/Cosmos-Reason2-2B", os.environ["COSMOS"])
    link(work / "reference", os.environ["ISAAC"])
    link(work / "inputs/held", CONFIG / "held_frames")
    link(work / "inputs/calibration", CAL)
    (work / "receipts").mkdir(exist_ok=True)


def runtime(cache, work, name):
    """Isolate the two Isaac revisions, Python extensions and TensorRT libraries."""
    native = cache / "native"
    deploy = source_path(cache, "deployment")
    env = os.environ.copy()
    env.update(
        NATIVE_ROOT=str(work),
        FLASHRT_SOURCE=str(source_path(cache, "flashrt")),
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
        SIM_PYTHON=env["PYTHON"],
        PYTHONDONTWRITEBYTECODE="1",
    )
    paths = [HERE / "common"]
    if name == "tensorrt":
        paths.extend([deploy, deploy / "scripts/deployment", native / "trt-deps"])
        env["LD_LIBRARY_PATH"] = str(native / "trt-deps/tensorrt_libs") + ":" + env["LD_LIBRARY_PATH"]
    elif name == "apxinf":
        paths.extend([deploy, source_path(cache, "apxinf") / "python/apxinf", native / "apxinf"])
        env["LD_PRELOAD"] = str(native / "apxinf/scope.so")
    else:
        paths.append(env["ISAAC"])
        if name == "flashrt":
            paths.append(native / "flashrt/source")
    env["PYTHONPATH"] = os.pathsep.join(map(str, paths))
    return env


def install(py, native, method, offline):
    if method not in EXTRAS:
        return
    name, pins = EXTRAS[method]
    target = native / name

    def check(folder):
        found = json.loads(
            subprocess.check_output(
                py
                + [
                    "-c",
                    "import importlib.metadata as m,sys,json; print(json.dumps({d.name:d.version for d in m.distributions(path=[sys.argv[1]])}))",
                    str(folder),
                ],
                text=True,
            )
        )
        actual = {re.sub(r"[-_.]+", "-", k).lower(): v for k, v in found.items()}
        if not all(actual.get(k.replace("_", "-")) == v for k, v in (p.split("==") for p in pins)):
            raise SystemExit(f"Missing or incompatible packages in {folder}. Choose a fresh --cache.")

    if target.is_dir():
        check(target)
        return
    if offline:
        raise SystemExit(f"Missing {method} dependencies. Run --setup-only online first.")
    with tempfile.TemporaryDirectory(dir=native) as tmp:
        stage = Path(tmp) / name
        subprocess.run(
            [
                py[0],
                "-I",
                "-m",
                "pip",
                "install",
                "--no-cache-dir",
                "--no-deps",
                "--target",
                str(stage),
                *pins,
            ],
            check=True,
        )
        check(stage)
        stage.rename(target)


def sources(args, py):
    names = {"reference"}
    if {"apxinf", "tensorrt"}.intersection(args.methods):
        names.add("deployment")
    if "flashrt" in args.methods:
        names.update(("flashrt", "cutlass"))
    if "apxinf" in args.methods:
        names.add("apxinf")
    if args.libero:
        names.add("libero")
    os.environ["BASELINES_OFFLINE"] = str(int(args.offline))
    subprocess.run(py + [str(HERE / "sources.py"), str(args.cache), *sorted(names)], check=True)
    return {name: SOURCES[name][1] for name in sorted(names)}


def simulate(args, py, work):
    import rollouts

    repo = source_path(args.cache, "libero")
    rollouts.simulator(args, "4090", py, verified_repo=repo)
    sim = work / "sim"
    link(sim / "LIBERO", repo)
    link(sim / "deps", os.environ["LIBERO_EXTRA"])
    root = repo / "libero/libero"
    paths = {
        "benchmark_root": root,
        "bddl_files": root / "bddl_files",
        "init_states": root / "init_files",
        "assets": root / "assets",
        "datasets": sim / "datasets",
    }
    (sim / "datasets").mkdir(exist_ok=True)
    (sim / "config").mkdir(exist_ok=True)
    (sim / "config/config.yaml").write_text(json.dumps({k: str(v) for k, v in paths.items()}))


def build(args, py, work, method, driver, nvcc):
    cache = args.cache
    native = cache / "native"
    native.mkdir(exist_ok=True)
    install(py, native, method, args.offline)
    out = native / method
    if method == "tensorrt":
        out = native / "tensorrt-work/tensorrt"
    out.mkdir(parents=True, exist_ok=True)
    signature = hashlib.sha256(json.dumps([SOURCES, EXTRAS, driver, nvcc], sort_keys=True).encode())
    for path in [
        HERE / method / "build.sh",
        *sorted((HERE / method).glob("*.py")),
        *sorted((HERE / method).glob("*.c")),
        CAL / "manifest.json",
        CONFIG / "weights.sha256",
        CONFIG / "requirements.txt",
    ]:
        signature.update(path.read_bytes())
    marker = out / ".prepared"
    if marker.exists() and marker.read_text() != signature.hexdigest():
        raise SystemExit(f"{method} sources or toolchain changed. Select a fresh --cache.")
    if not marker.exists():
        print("Building", method, flush=True)
        cmd = ["bash", str(HERE / method / "build.sh")]
        if method == "apxinf":
            subprocess.run(cmd + [source_path(cache, method), out], check=True)
        elif method == "flashrt":
            subprocess.run(
                cmd + [source_path(cache, method), source_path(cache, "cutlass"), out, native / "flash-deps"],
                check=True,
            )
        else:
            inputs(out.parent)
            subprocess.run(cmd, cwd=out.parent, env=runtime(cache, out.parent, method), check=True)
    if method == "tensorrt":
        plans = out / "deploy/engines"
        files = [
            *plans.glob("*.engine"),
            plans / "action_head_constants.pt",
            out / "llm_visual_indices_bf16.engine",
        ]
        if len(files) != 10 or not all(p.is_file() and p.stat().st_size for p in files):
            raise SystemExit("Incomplete TensorRT build.")
        link(work / "tensorrt", out)
    elif method == "apxinf":
        if not (out / "scope.so").is_file() or not any(out.glob("apxinf_py*.so")):
            raise SystemExit("Incomplete APXINF build.")
    elif method == "flashrt":
        lib = out / "source/flash_rt"
        if not all(any(lib.glob(pattern)) for pattern in ("flash_rt_kernels*.so", "flash_rt_fa2*.so")):
            raise SystemExit("Incomplete FlashRT build.")
        folder = out / "calibration"
        folder.mkdir(exist_ok=True)
        link(work / "flashrt/calibration", folder)
        if not all((folder / f"t{i:02}.pt").is_file() for i in range(10)):
            subprocess.run(
                py + [str(HERE / "flashrt/capture.py")],
                cwd=work,
                env=runtime(cache, work, "reference"),
                check=True,
            )
    if not marker.exists():
        marker.write_text(signature.hexdigest())
