"""Acquire immutable vendor sources outside the checkout using the managed Python 3.12."""

import hashlib
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

# Codeload archives are verified before extraction and before running any build code.
SOURCES = {
    "reference": (
        "NVIDIA/Isaac-GR00T",
        "c56f54128d92f743889b7e4cecfc1ceafd88739e",
        "e7d6b5f18e2e011b690ce9171b189cef34d374f8b6d1ce07aed8cdfb19bc6e33",
    ),
    "deployment": (
        "NVIDIA/Isaac-GR00T",
        "9fbe86ad985f909d412165033267e9cff239b64c",
        "917030d54cd9a39f35ac92d75b7c9653834867be5f60a794938cee9a0a73c258",
    ),
    "apxinf": (
        "infinigence/ApxInf",
        "4873b7c5f0a9a44b0d2cce990794f965f77eb7cc",
        "2f1225f152b9d9425946ada586e7b8d9c63b9d03fb90e90cd38be466fe308f65",
    ),
    "flashrt": (
        "flashrt-project/FlashRT",
        "86ef457d16ce5ea490d94493991e76078fcaa97d",
        "204d5a90c2c152a78cda48e09a533b9a55864d262e16c9c078206906428e6256",
    ),
    "cutlass": (
        "NVIDIA/cutlass",
        "v4.4.2",
        "ef62816841b8cbcd0ed3ec45d3ab56cf67d569a0f39329b43eeeebea86f58473",
    ),
    "libero": (
        "Lifelong-Robot-Learning/LIBERO",
        "8f1084e3132a39270c3a13ebe37270a43ece2a01",
        "05ffcf8349b2e7ef31b038451253d76ca757debbf88c3a0c1de569ca38a80b14",
    ),
}


def source_path(cache, name):
    return cache / "sources" / (name + "-" + SOURCES[name][1])


def fetch(cache, name, offline):
    repo, revision, expected = SOURCES[name]
    target = source_path(cache, name)
    if target.exists():
        stamp = target / ".verified"
        if stamp.is_file() and stamp.read_text().strip() == expected:
            return
        raise SystemExit(f"Incomplete source cache for {repo}. Select a fresh --cache.")
    target.parent.mkdir(parents=True, exist_ok=True)
    archive = target.with_name(revision + ".tar.gz")
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        if not archive.is_file():
            if offline:
                raise SystemExit(f"Missing source for {repo} at {revision}. Run setup online first.")
            archive = Path(tmp) / "source.tar.gz"
            url = f"https://codeload.github.com/{repo}/tar.gz/{revision}"
            subprocess.run(
                ["curl", "-fsSL", "--retry", "3", "--connect-timeout", "20", "-o", str(archive), url],
                check=True,
            )
        with archive.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Archive digest mismatch for {repo} at {revision}")
        dest = Path(tmp) / "tree"
        with tarfile.open(archive) as tar:
            tar.extractall(dest, filter="data")
        (tree,) = dest.iterdir()
        (tree / ".verified").write_text(expected)
        tree.rename(target)


if __name__ == "__main__":
    for item in sys.argv[2:]:
        fetch(Path(sys.argv[1]), item, os.environ.get("BASELINES_OFFLINE") == "1")
