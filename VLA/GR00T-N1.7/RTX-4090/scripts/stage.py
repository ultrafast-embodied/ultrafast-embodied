"""Stage the 4090_best runtime outside the repository without running it."""
import argparse
import os
from pathlib import Path
import shutil


GPU_ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = GPU_ROOT.parent
REPOSITORY = MODEL_ROOT.parents[1]
VERSION = "4090_best"
CALIBRATION_FILES = ("source code/kernels/cond.npz", "source code/kernels/ranges.npz")


def build_path(path):
    """Restore the paths expected by the 4090_best runtime and evaluation harness."""
    group, *parts = path.parts
    if group == "kernels":
        return Path("source code") / path
    if group == "tests":
        return Path("source code") / (Path(*parts) if parts[0] == "dev" else path)
    if path == Path("config/variant"):
        return Path("scripts/variant")
    if group == "scripts":
        return Path("source code" if parts[0] == "build" else "scripts") / path.name
    return Path("source code", *parts)


def write_launcher(destination):
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        'cd "$(dirname "$0")"',
        "bash scripts/prepare.sh",
        'export ROUNDS="${ROUNDS:-100}"',
        'exec bash "scripts/run_all.sh" "$@"',
    ]
    launcher = destination / "run.sh"
    launcher.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    launcher.chmod(0o755)


def stage(version, bundle, destination):
    """Use checked-in calibration by default or an explicit local release bundle."""
    if version != VERSION:
        raise ValueError(f"Unknown release: {version}")
    destination = destination.expanduser().resolve()
    if destination.is_relative_to(REPOSITORY):
        raise ValueError("Choose a new build directory outside the repository")
    if destination.exists():
        raise FileExistsError(destination)

    source = GPU_ROOT
    # Keep project notices and GR00T license texts together in standalone builds.
    files = {Path(name): REPOSITORY / name for name in ("LICENSE", "NOTICE")}
    for name in ("NVIDIA-Open-Model", "Isaac-GR00T", "LIBERO", "Ultrafast-Bench", "PyTorch"):
        notice = Path("licenses", name + ".txt")
        files[notice] = MODEL_ROOT / notice
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    for group in ("config", "kernels", "scripts", "src", "tests"):
        for path in (source / group).rglob("*"):
            if path == GPU_ROOT / "scripts/stage.py" or not path.is_file():
                continue
            if "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            if path.name == ".env" or path.name.startswith(".env."):
                continue
            if path.parent == source / "config" / "calibration":
                continue
            relative = build_path(path.relative_to(source))
            if relative in files:
                raise ValueError(f"Duplicate build path: {relative}")
            files[relative] = path

    for name in CALIBRATION_FILES:
        path = (bundle / name if bundle else source / "config" / "calibration" / Path(name).name)
        path = path.resolve(strict=True)
        if not path.is_file():
            raise FileNotFoundError(path)
        files[Path(name)] = path

    destination.mkdir(parents=True)
    for relative, path in files.items():
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    write_launcher(destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=(VERSION,), nargs="?", default=VERSION)
    parser.add_argument("destination", type=Path, help="new directory outside the checkout")
    parser.add_argument(
        "--bundle", type=Path,
        help="override the bundled calibration with an existing release directory",
    )
    args = parser.parse_args()
    root = os.environ.get("LIBERO_BUNDLE_ROOT")
    bundle = args.bundle or (Path(root) / args.version if root else None)
    if bundle:
        bundle = bundle.expanduser()
    if bundle and not bundle.is_dir():
        parser.error("Release directory not found. Use --bundle or set LIBERO_BUNDLE_ROOT.")
    print(stage(args.version, bundle, args.destination))
