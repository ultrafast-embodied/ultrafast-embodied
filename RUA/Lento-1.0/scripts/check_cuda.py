"""Check the CUDA linker and optionally build vLLM's FlashInfer TopK without inference."""

import argparse
import ctypes
import os
from pathlib import Path
import shlex
import subprocess
import tempfile


def check_link(work):
    cuda = Path(os.environ["CUDA_HOME"])
    link = Path(os.environ["VLA_STATE"]) / "link/libcudart.so"
    runtime = cuda / "lib/libcudart.so.13"
    if not (runtime.is_file() and link.is_file() and link.samefile(runtime)):
        raise SystemExit("Missing or stale private libcudart.so. Rerun scripts/setup.sh.")

    # Use the same search paths and library names as FlashInfer's JIT linker.
    probe = work / "probe.so"
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    try:
        subprocess.run(
            [*compiler, "-shared", "-Wl,--no-as-needed", f"-L{cuda}/lib64",
             f"-L{cuda}/lib64/stubs", "-lcudart", "-lcuda", "-o", str(probe)],
            check=True,
        )
        ctypes.CDLL(str(probe))
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"CUDA link check failed. Check CXX, CUDA 13 and the driver. {exc}")
    print("CUDA link check passed (-lcudart -lcuda)")


def check_topk(work):
    # An existing JIT cache could hide a broken compiler or linker.
    os.environ.update(FLASHINFER_CUDA_ARCH_LIST="8.0", FLASHINFER_WORKSPACE_BASE=str(work))
    from flashinfer.jit.topk import gen_topk_module
    import torch

    spec = gen_topk_module()
    artifact = spec.jit_library_path
    if not artifact.resolve().is_relative_to(work) or artifact.exists():
        raise SystemExit("Expected an empty private FlashInfer workspace.")
    spec.build_and_load()
    if not artifact.is_file() or torch.cuda.is_initialized():
        raise SystemExit("Expected a new topk.so without GPU initialization.")
    print("FlashInfer TopK (SM80) built and loaded from a clean cache")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topk", action="store_true")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    with tempfile.TemporaryDirectory(prefix="cuda-check-", dir=os.environ["TMPDIR"]) as tmp:
        check_link(Path(tmp))
        if args.topk:
            check_topk(Path(tmp))
