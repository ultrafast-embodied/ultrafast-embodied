"""Build the 8-row x07 plugin, SM80 prefill and Molmo, and runtime CUDA libraries."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import argparse
import ctypes
import hashlib
import json
import os
import subprocess as sp
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
K = ROOT / "8x-A800-80GB" / "kernels"
STATE = ROOT / ".vla"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hash(src):
    h = hashlib.sha256()
    for f in sorted(src.rglob("*")):
        if f.is_file() and f.suffix in {".py", ".cpp", ".cu", ".cuh", ".h", ".hpp"}:
            h.update(str(f.relative_to(src)).encode() + b"\0")
            h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def inputs():
    files = [*K.rglob("*"), Path(__file__).resolve()]
    return {
        str(p.relative_to(ROOT)): sha(p)
        for p in sorted(files)
        if p.is_file()
        and p.suffix in (".cu", ".cuh", ".h", ".hpp", ".cpp", ".py", ".json")
    }


def fetch_archive(name, entry):
    digest = entry["sha256"] if isinstance(entry, dict) else entry
    url = entry["url"] if isinstance(entry, dict) else None
    candidates = []
    if os.getenv("VLA_VENDOR_ARCHIVES"):
        candidates.append(Path(os.environ["VLA_VENDOR_ARCHIVES"]).expanduser() / name)
    candidates.extend([K / "vendor" / name, STATE / "cache/vendor" / name])
    for path in candidates:
        if path.is_file():
            if sha(path) == digest:
                return path
            if path != STATE / "cache/vendor" / name:
                raise ValueError(f"Archive hash mismatch {path}")
    if not url:
        raise FileNotFoundError(f"Missing vendor archive {name}")
    cache_dir = STATE / "cache/vendor"
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / name
    tmp = cache_dir / f"{name}.{os.getpid()}.part"
    print(f"Fetching {name} from {url}", flush=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Ultrafast-Embodied"})
        with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
        if sha(tmp) != digest:
            raise ValueError(f"Downloaded archive hash mismatch for {name}")
        tmp.replace(dest)
    finally:
        if tmp.exists():
            tmp.unlink()
    return dest


def headers(target):
    checks = json.loads((K / "vendor/archives.json").read_text())
    includes = []
    for name, entry in checks.items():
        file = fetch_archive(name, entry)
        sub = "include" if name.startswith("cutlass-") else "csrc/flash_attn/src"
        member = Path(name.removesuffix(".tar.gz")) / sub
        sp.run(["tar", "-xzf", file, "-C", target, str(member)], check=True)
        includes.extend(["-I", str(target / member)])
    return includes


def targets():
    yield K / "decode/entry.cu", "decode/decode.so"
    yield K / "other/naivert/kernels.cu", "cu13/kernels.so"
    yield K / "other/ultrafast/driver.cu", "ultra/driver.so"
    yield K / "other/ultrafast/qwen_fa.cu", "ultra/qwen_fa.so"
    for f in sorted((K / "prefill/source").iterdir()):
        if f.suffix in (".cu", ".cpp"):
            yield f, f"a800/{f.stem}.so"


def compile_one(src, lib, out, includes):
    nvcc = os.environ["NVCC"]
    cuda = Path(os.environ["CUDA_HOME"])
    cmd = [
        nvcc,
        "-std=c++17",
        "-arch=sm_80",
        "-O3",
        "-Xcompiler=-fPIC",
        "--shared",
        "--cudart",
        "shared",
        "-L" + str(STATE / "link"),
        "-L" + str(cuda / "lib"),
    ]
    if src.name in ("driver.cu", "kernels.cu", "entry.cu"):
        cmd += ["-rdc=true"]
    if src.name == "entry.cu":
        cmd += ["-I", str(K / "decode/source")]
    if src.name.startswith(("lfa", "mfa", "qwen_fa")):
        cmd += [
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "-DFLASHATTENTION_DISABLE_DROPOUT",
            "-DFLASHATTENTION_DISABLE_BACKWARD",
            "-DCUTLASS_ENABLE_DIRECT_CUDA_DRIVER_CALL=1",
            *includes,
        ]
        cmd += (
            ["--prec-div=true", "--prec-sqrt=true", "-DUNFUSE_FMA"]
            if src.name.startswith("mfa")
            else ["--use_fast_math"]
        )
    cmd += [str(src)]
    if src.suffix == ".cpp":
        cmd.append("-l:libcublasLt.so.13")
    dest = out / lib
    dest.parent.mkdir(exist_ok=True)
    cmd += ["-o", str(dest)]
    log = dest.with_suffix(".log")
    with log.open("w") as f:
        res = sp.run(cmd, stdout=f, stderr=sp.STDOUT)
    if res.returncode:
        raise RuntimeError(f"{src.name} failed, see {log}\n{log.read_text()[-1800:]}")
    return lib, sha(dest)


def verify(dest):
    info = json.loads((dest / "manifest.json").read_text())
    if info["sources"] != inputs():
        raise ValueError("Kernel inputs changed. Run scripts/build.sh again.")
    expected = {lib for _, lib in targets()}
    if len(expected) != 35 or expected != set(info["libraries"]):
        raise ValueError("Incomplete CUDA build")
    for name, digest in info["libraries"].items():
        file = dest / name
        if sha(file) != digest:
            raise ValueError(f"Library hash mismatch: {name}")
        library = ctypes.CDLL(str(file))
        if name == "decode/decode.so":
            for symbol in (
                "norm8",
                "delta_proj8",
                "grouped_attention8",
                "gate8",
                "head8",
                "last8",
            ):
                getattr(library, symbol)
    cfg = json.loads((dest / "x07.json").read_text())
    if (
        Path(cfg["plugin"]) != dest / "decode/decode.so"
        or Path(cfg["source"]) != K / "decode/source"
        or cfg["sha"] != source_hash(K / "decode/source")
        or cfg["library"] != info["libraries"]["decode/decode.so"]
    ):
        raise ValueError("Stale decode configuration. Rebuild in this checkout.")
    print(
        f"Verified {len(expected)} shared libraries, including x07 {cfg['sha'][:12]}",
        flush=True,
    )


def build(jobs):
    out = Path(tempfile.mkdtemp(prefix="sm80-", dir=STATE / "builds"))
    print("Building into", out, flush=True)
    info = {
        "sources": inputs(),
        "libraries": {},
        "nvcc": sp.check_output([os.environ["NVCC"], "--version"], text=True).strip(),
    }
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=STATE / "tmp") as tmp:
        flags = headers(Path(tmp))
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futures = [
                pool.submit(compile_one, s, lib, out, flags) for s, lib in targets()
            ]
            for idx, fut in enumerate(as_completed(futures), 1):
                name, digest = fut.result()
                info["libraries"][name] = digest
                print(f"[{idx}/{len(futures)}] {name}", flush=True)
    info["elapsed_s"] = round(time.monotonic() - start, 2)
    cfg = dict(
        label="x07",
        run="integrated",
        adapter=str(K / "decode"),
        source=str(K / "decode/source"),
        plugin=str(out / "decode/decode.so"),
        sha=source_hash(K / "decode/source"),
        library=info["libraries"]["decode/decode.so"],
    )
    for name, data in [("manifest.json", info), ("x07.json", cfg)]:
        (out / name).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    verify(out)
    current = STATE / "current"
    pending = STATE / f"current.{os.getpid()}"
    pending.symlink_to(out.relative_to(STATE))
    pending.replace(current)
    print("Build ready in", info["elapsed_s"], "s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--check",
        action="store_true",
        help="Check the selected build without recompiling",
    )
    ap.add_argument("-j", "--jobs", type=int, default=int(os.getenv("BUILD_JOBS", "2")))
    args = ap.parse_args()
    if args.check:
        verify((STATE / "current").resolve(strict=True))
    elif args.jobs > 0:
        build(args.jobs)
    else:
        ap.error("Job count must be positive")
