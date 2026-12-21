"""Configure a local environment. Reused interpreters, assets and packages are read-only."""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess as sp
import sys
import tarfile
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / ".vla"
LOCK = ROOT / "scripts/locks"
NONO = "60f5c8240da81b5b8b5cc440d8f010f8a7e862265a3251bbe65edc9297474909"
NONO_URL = (
    "https://github.com/nolabs-ai/nono/releases/download/v0.82.0/"
    "nono-v0.82.0-x86_64-unknown-linux-musl.tar.gz"
)


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_dir(name, override, *locations):
    if override:
        locations = [Path(override).expanduser()]
    for folder in locations:
        if folder.is_dir():
            return folder.resolve()
    raise SystemExit(
        "Missing " + name + ". Supply " + name + " as an absolute directory."
    )


def link(source, dest):
    if not source.exists():
        raise SystemExit(f"Required input missing: {source}")
    if dest.is_symlink() and dest.resolve() == source.resolve():
        return
    if dest.exists() and not dest.is_symlink():
        raise SystemExit(f"Refusing to replace {dest}")
    tmp = dest.with_name(dest.name + f".{os.getpid()}")
    tmp.symlink_to(source.absolute())
    tmp.replace(dest)


def python312(candidate):
    if not candidate:
        raise SystemExit("Install Python 3.12 or supply --python /path/to/python3.12")
    sp.run(
        [
            str(candidate),
            "-I",
            "-B",
            "-c",
            "import sys; assert sys.version_info[:2]==(3,12), 'Python 3.12 required'",
        ],
        check=True,
    )
    return Path(candidate).absolute()


def install(args, host):
    server = host / ".venv"
    client = host / ".venv-rpent"
    vendors = host / "vendor/pkgs"
    if args.sim_packages:
        vendors = Path(args.sim_packages).expanduser().resolve()
    if (
        not args.fresh
        and not args.wheelhouse
        and (server / "bin/python").is_file()
        and (client / "bin/python").is_file()
        and all((vendors / lock.stem).is_dir() for lock in (LOCK / "vendor").glob("*.txt"))
    ):
        print("Using existing Python environments read-only:", host, flush=True)
        python312(server / "bin/python")
        python312(client / "bin/python")
        return server, client, vendors

    if args.sim_packages and not (args.fresh or args.wheelhouse):
        raise SystemExit("Incomplete VLA_HOST or VLA_SIM_PACKAGES. Check both virtual environments and simulation packages.")

    default = shutil.which("python3.12")
    if not default and (server / "bin/python").is_file():
        default = str((server / "bin/python").resolve())
    py = python312(shutil.which(args.python) if args.python else default)
    key = hashlib.sha256(
        b"".join(f.read_bytes() for f in sorted(LOCK.rglob("*")) if f.is_file())
    )
    private = STATE / "deps" / key.hexdigest()[:16]
    private.mkdir(parents=True, exist_ok=True)
    pip = [
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--no-deps",
        "--no-input",
    ]
    if args.wheelhouse:
        pip += ["--no-index", "--find-links", str(Path(args.wheelhouse).resolve())]
    os.environ.update(
        PIP_CACHE_DIR=str(STATE / "cache/pip"), PIP_REQUIRE_VIRTUALENV="true"
    )
    for role in ("a800", "rpent"):
        env = private / role
        if not (env / ".installed").exists():
            sp.run([str(py), "-I", "-m", "venv", str(env)], check=True)
            sp.run(
                [
                    str(env / "bin/python"),
                    *pip,
                    "-r",
                    str(LOCK / f"requirements-{role}.lock"),
                ],
                check=True,
            )
            (env / ".installed").touch()
    packages = private / "simulation"
    packages.mkdir(exist_ok=True)
    for lock in sorted((LOCK / "vendor").glob("*.txt")):
        dst = packages / lock.stem
        if not (dst / ".installed").exists():
            sp.run(
                [
                    str(private / "a800/bin/python"),
                    *pip,
                    "--target",
                    str(dst),
                    "--upgrade",
                    "-r",
                    str(lock),
                ],
                check=True,
            )
            (dst / ".installed").touch()
    return private / "a800", private / "rpent", packages


def configure_nono(host):
    bin_dir = STATE / "bin"
    bin_dir.mkdir(exist_ok=True)
    dest = bin_dir / "nono"
    candidates = [
        os.getenv("NONO_BIN"),
        host / ".tools/bin/nono",
        dest,
        shutil.which("nono"),
    ]
    for item in candidates:
        if item and Path(item).is_file() and sha(Path(item)) == NONO:
            if Path(item).absolute() != dest:
                shutil.copyfile(item, dest.with_suffix(".new"))
                dest.with_suffix(".new").replace(dest)
            break
    else:
        print("Installing nono 0.82.0 locally", flush=True)
        with tempfile.TemporaryDirectory(dir=STATE) as tmp:
            archive = Path(tmp) / "nono.tar.gz"
            urllib.request.urlretrieve(NONO_URL, archive)
            with tarfile.open(archive, "r:gz") as f:
                data = f.extractfile("nono").read()
            if hashlib.sha256(data).hexdigest() != NONO:
                raise ValueError("Unexpected nono binary. Check NONO_BIN.")
            dest.write_bytes(data)
    dest.chmod(0o700)
    sp.run([str(dest), "--version"], check=True)


def configure_vendor_archives(host, wheelhouse=None):
    manifest = ROOT / "8x-A800-80GB/kernels/vendor/archives.json"
    checks = json.loads(manifest.read_text())
    cache_dir = STATE / "cache/vendor"
    cache_dir.mkdir(parents=True, exist_ok=True)
    offline = bool(wheelhouse)
    for name, entry in checks.items():
        digest = entry["sha256"] if isinstance(entry, dict) else entry
        url = entry["url"] if isinstance(entry, dict) else None
        dest = cache_dir / name
        if dest.is_file() and sha(dest) == digest:
            continue
        candidates = []
        if os.getenv("VLA_VENDOR_ARCHIVES"):
            candidates.append(Path(os.environ["VLA_VENDOR_ARCHIVES"]).expanduser() / name)
        if wheelhouse:
            candidates.append(Path(wheelhouse).expanduser().resolve() / name)
        candidates.extend([
            host / "vendor/archives" / name,
            ROOT / "8x-A800-80GB/kernels/vendor" / name,
        ])
        for item in candidates:
            if item.is_file() and sha(item) == digest:
                if dest.exists() and not dest.is_symlink():
                    dest.unlink()
                link(item, dest)
                break
        else:
            if offline or not url:
                raise SystemExit(
                    f"Missing vendor archive {name}. Place it in --wheelhouse (or set VLA_VENDOR_ARCHIVES): {url or name}"
                )
            print(f"Fetching {name} for SM80 kernels", flush=True)
            tmp = cache_dir / f"{name}.{os.getpid()}.part"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Ultrafast-Embodied"})
                with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        out.write(chunk)
                if sha(tmp) != digest:
                    raise ValueError(f"Unexpected checksum for {name}. Check VLA_VENDOR_ARCHIVES.")
                tmp.replace(dest)
            finally:
                if tmp.exists():
                    tmp.unlink()


def configure_data(models, assets):
    private = STATE / "models"
    private.mkdir(exist_ok=True)
    pins = json.loads((ROOT / "docs/models.json").read_text())
    for name, data in pins.items():
        source = models / name
        alias = "siglip2" if name.startswith("siglip2-") else name
        if alias == "siglip2" and not source.exists():
            source = models / alias
        if name == "FastSAM-x.pt":
            if not source.is_file() or sha(source) != data["sha256"]:
                raise SystemExit("Missing or incorrect FastSAM-x.pt in " + str(models))
        else:
            for fname, meta in data["manifest"].items():
                if fname == "config.json" or fname.endswith(".safetensors"):
                    file = source / fname
                    if not file.is_file() or file.stat().st_size != meta["size"]:
                        raise SystemExit(
                            "Missing or unexpected model file " + str(file)
                        )
        link(source, private / alias)
    link(models / "Lento-1.0", private / "Qwen-Lento-1.0")
    # Materialize the small Python package privately. No symlink is written into tracked assets.
    sim = STATE / "libero"
    sim.mkdir(exist_ok=True)
    shutil.copytree(
        ROOT / "benchmarks/vendor/LIBERO/libero",
        sim / "libero",
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("assets", "__pycache__"),
    )
    mod = sim / "libero/libero"
    link(assets, mod / "assets")
    config = {
        "assets": mod / "assets",
        "bddl_files": mod / "bddl_files",
        "benchmark_root": mod,
        "datasets": mod.parent / "datasets",
        "init_states": mod / "init_files",
    }
    (sim / "config.yaml").write_text(
        json.dumps({k: str(p) for k, p in config.items()}, indent=2) + "\n"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--host",
        default=os.getenv("VLA_HOST"),
        help="Optional read-only dependency root",
    )
    ap.add_argument(
        "--models",
        default=os.getenv("VLA_MODELS"),
        help="Directory with the five model checkpoints",
    )
    ap.add_argument(
        "--assets", default=os.getenv("LIBERO_ASSETS"), help="LIBERO assets directory"
    )
    ap.add_argument("--sim-packages", default=os.getenv("VLA_SIM_PACKAGES"))
    ap.add_argument("--python", default=os.getenv("VLA_PYTHON"))
    ap.add_argument(
        "--fresh",
        action="store_true",
        help="Install the pinned Python environment in .vla/",
    )
    ap.add_argument("--wheelhouse", help="Local pip wheelhouse for fresh offline setup")
    args = ap.parse_args()
    if os.uname().machine != "x86_64" or sys.platform != "linux":
        ap.error("Linux x86_64 is required")
    for prog in ("bash", "ffmpeg", "g++", "tar", "curl", "sha256sum", "nvidia-smi"):
        if not shutil.which(prog):
            ap.error("Missing system tool " + prog)
    for lib in ("libseccomp.so.2", "libEGL.so.1"):
        ctypes.CDLL(lib)
    host = (
        Path(args.host).expanduser().resolve()
        if args.host
        else next(
            (
                d
                for d in [ROOT, *ROOT.parents, Path.home() / "lento"]
                if (d / ".venv/bin/python").exists() and (d / "models").is_dir()
            ),
            ROOT,
        )
    )
    prepared = Path.home() / ".cache/lento-ultrafast"
    models = find_dir("VLA_MODELS", args.models, host / "models", ROOT / "models",
                      prepared / "models")
    assets = find_dir(
        "LIBERO_ASSETS",
        args.assets,
        host / "libero-assets",
        ROOT / "libero-assets",
        prepared / "LIBERO/libero/libero/assets",
    )
    for subdir in ("cache", "tmp", "config", "data", "home", "builds", "client/tmp"):
        (STATE / subdir).mkdir(exist_ok=True, parents=True)
    os.environ["TMPDIR"] = str(STATE / "tmp")
    for folder in (
        "stable_hope_objects",
        "stable_scanned_objects",
        "turbosquid_objects",
    ):
        if not (assets / folder).is_dir():
            raise SystemExit(f"Missing LIBERO resources at {assets / folder}")
    configure_data(models, assets)
    configure_nono(host)
    configure_vendor_archives(host, wheelhouse=args.wheelhouse)
    server, client, vendors = install(args, host)
    site = Path("lib/python3.12/site-packages")
    cuda = Path(
        os.environ.get("VLA_CUDA_HOME", server / site / "nvidia/cu13")
    ).resolve()
    for item in (
        "bin/nvcc",
        "lib/libcudart.so.13",
        "lib/libcublasLt.so.13",
        "lib/libcudadevrt.a",
    ):
        if not (cuda / item).is_file():
            raise SystemExit("Missing CUDA 13 component " + str(cuda / item))
    links = STATE / "link"
    links.mkdir(exist_ok=True)
    link(cuda / "lib/libcudart.so.13", links / "libcudart.so")
    sim = [vendors / f.stem for f in sorted((LOCK / "vendor").glob("*.txt"))]
    for folder in sim:
        if not folder.is_dir():
            raise SystemExit(f"Missing {folder}. Try setup.sh --fresh.")
    cfg = dict(
        VLA_SERVER=server,
        VLA_CLIENT=client,
        VLA_SIM_PATH=os.pathsep.join(map(str, sim)),
        CUDA_HOME=cuda,
        VLA_CHECKOUT=ROOT,
    )
    exports = "".join(f"export {k}={shlex.quote(str(v))}\n" for k, v in cfg.items())
    file = STATE / "config.new"
    file.write_text(exports)
    sp.run(["bash", "scripts/check_env.sh", str(file)], cwd=ROOT, check=True)
    file.replace(STATE / "config.sh")
    print("Environment ready in", STATE)


if __name__ == "__main__":
    main()
