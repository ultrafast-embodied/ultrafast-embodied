"""Reject stale service settings while allowing local checkpoint paths."""

from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
PRESET = ROOT / "runtime/RUAInfer/configs/lento/a800_8gpu.yaml"
WEIGHTS = (
    "qwen27b.model",
    "qwen27b.speculative.draft_model",
    "molmo.model",
    "fastseg.options.detector_checkpoint",
    "fastseg.options.matcher_checkpoint",
)


def check(local, reference=PRESET):
    expected = yaml.safe_load(reference.read_text())
    actual = yaml.safe_load(local.read_text())
    for name in WEIGHTS:
        left, right = expected["endpoints"], actual["endpoints"]
        *path, key = name.split(".")
        for part in path:
            left, right = left[part], right[part]
        if not Path(right[key]).exists():
            raise FileNotFoundError(right[key])
        left[key] = right[key]
    if expected != actual:
        raise ValueError(f"{local} differs from {reference} beyond local weights")


def service_config(local, media, dest):
    """Point vLLM at this run's media store after checking the full preset."""
    check(local)
    cfg = yaml.safe_load(local.read_text())
    cfg["endpoints"]["qwen27b"]["args"]["allowed_local_media_path"] = str(media.resolve(strict=True))
    dest.write_text(yaml.safe_dump(cfg, sort_keys=False))


if __name__ == "__main__":
    if len(sys.argv) == 4:
        service_config(*map(Path, sys.argv[1:]))
    else:
        check(Path(sys.argv[1]))
