"""Fetch the pinned LIBERO checkout and optional Lento weights outside Git."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import time
from urllib.parse import quote
from urllib.request import Request, urlopen

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "RUA/Lento-1.0/docs/models.json"
LIBERO = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
SOURCE = "https://github.com/Lifelong-Robot-Learning/LIBERO.git"
FASTSAM = "https://github.com/ultralytics/assets/releases/download/v8.4.0/FastSAM-x.pt"
DEFAULT = Path.home() / ".cache/lento-ultrafast"


def objects():
    for name, record in json.loads(MANIFEST.read_text()).items():
        if name == "FastSAM-x.pt":
            yield Path(name), FASTSAM, record
            continue
        base = f"https://huggingface.co/{record['repository']}/resolve/{record['revision']}"
        for file, meta in record["manifest"].items():
            yield Path(name, file), f"{base}/{quote(file)}", meta


def matches(path, meta):
    if not path.is_file() or path.stat().st_size != meta["size"]:
        return False
    if meta.get("sha256"):
        digest, expected = hashlib.sha256(), meta["sha256"]
    else:
        # The manifest records the Git blob ID for small non-LFS files.
        digest = hashlib.sha1(f"blob {meta['size']}\0".encode(), usedforsecurity=False)
        expected = meta["blobId"]
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest() == expected


def fetch(path, url, meta, offline):
    if path.exists() or path.is_symlink():
        if not matches(path, meta):
            raise ValueError(f"Existing file differs from the manifest: {path}. Choose a new root.")
        return
    if offline:
        raise FileNotFoundError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    if partial.is_symlink():
        raise ValueError(f"Unexpected symlink: {partial}")
    for attempt in range(3):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset == meta["size"] and matches(partial, meta):
            break
        req = Request(url, headers={"User-Agent": "Ultrafast-Embodied"})
        if url.startswith("https://huggingface.co/") and os.getenv("HF_TOKEN"):
            req.add_unredirected_header("Authorization", "Bearer " + os.environ["HF_TOKEN"])
        if 0 < offset < meta["size"]:
            req.add_header("Range", f"bytes={offset}-")
        try:
            with urlopen(req, timeout=120) as response:
                if response.status == 206 and not response.headers.get(
                        "Content-Range", "").startswith(f"bytes {offset}-"):
                    raise OSError("Unexpected download range")
                with partial.open("ab" if response.status == 206 else "wb") as out:
                    shutil.copyfileobj(response, out, 4 << 20)
        except OSError as exc:
            if attempt == 2:
                raise RuntimeError(f"Cannot fetch {path.name}: {exc}") from None
            time.sleep(2 ** attempt)
            continue
        if matches(partial, meta):
            break
        if partial.stat().st_size >= meta["size"]:
            raise ValueError(f"Digest mismatch: {partial}")
    else:
        raise ValueError(f"Incomplete download: {partial}. Rerun to resume.")
    # Publish complete files only, never replace a user's existing checkpoint.
    os.link(partial, path)
    partial.unlink()


def libero(root, offline):
    dest = root / "LIBERO"
    if not dest.exists():
        if offline:
            raise FileNotFoundError(dest)
        with tempfile.TemporaryDirectory(dir=root, prefix=".libero-") as tmp:
            pending = Path(tmp) / "checkout"
            subprocess.run(["git", "init", "-q", pending], check=True)
            git = ["git", "-C", pending]
            subprocess.run(git + ["fetch", "--depth=1", SOURCE, LIBERO], check=True)
            subprocess.run(git + ["checkout", "--detach", LIBERO], check=True)
            pending.rename(dest)
    git = ["git", "--no-optional-locks", "-C", dest]
    if subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() != LIBERO:
        raise ValueError(f"Unexpected LIBERO revision in {dest}")
    if subprocess.check_output(git + ["status", "--porcelain", "--untracked-files=no", "--", "libero"]):
        raise ValueError(f"Modified or missing files in {dest}/libero")
    data = dest / "libero/libero"
    for name in ("init_files", "bddl_files", "assets/stable_hope_objects",
                 "assets/stable_scanned_objects", "assets/turbosquid_objects"):
        if not (data / name).is_dir():
            raise FileNotFoundError(data / name)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=["rua", "libero"])
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--offline", action="store_true", help="verify without downloading")
    parser.add_argument("--plan", action="store_true", help="list sources and sizes without writing")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    if root.is_relative_to(REPO):
        parser.error("Choose a data root outside this repository.")
    files = list(objects()) if args.target == "rua" else []
    print(f"LIBERO {LIBERO} from {SOURCE}")
    if files:
        print(f"Model files: {sum(meta['size'] for _, _, meta in files)/1e9:.2f} GB")
    if args.plan:
        for path, url, meta in files:
            print(path, meta["size"], url)
        return
    if not args.offline:
        root.mkdir(parents=True, exist_ok=True)
    models = root / "models"
    if files and not args.offline:
        pending = sum(meta["size"] for name, _, meta in files if not (models / name).exists())
        free = shutil.disk_usage(models if models.is_dir() else root).free
        print(f"Remaining model files: {pending/1e9:.2f} GB before resume, free: {free/1e9:.2f} GB")
    data = libero(root, args.offline)
    for name, url, meta in files:
        if not (models / name).parent.resolve().is_relative_to(models.resolve()):
            raise ValueError(f"Unexpected model directory: {name.parent}")
        print("Verifying" if args.offline else "Preparing", name, flush=True)
        fetch(models / name, url, meta, args.offline)
    print("export LIBERO_ASSETS=" + shlex.quote(str(data / "assets")))
    if files:
        print("export VLA_MODELS=" + shlex.quote(str(models)))


if __name__ == "__main__":
    main()
