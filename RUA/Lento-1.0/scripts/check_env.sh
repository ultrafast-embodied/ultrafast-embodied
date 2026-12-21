#!/usr/bin/env bash
set -euo pipefail
export VLA_CONFIG_FILE=$1
source "$(dirname "$0")/env.sh"
"$NVCC" --version | tail -2
python -B scripts/check_cuda.py
python -B - <<'PY'
import os, yaml, torch, ruainfer, rpent
from pathlib import Path
root = Path.cwd()
for m, folder in ((ruainfer,"RUAInfer"),(rpent,"RPent")):
    assert Path(m.__file__).resolve().is_relative_to(root/"runtime"/folder), m.__file__
model = Path(os.environ["MODEL_ROOT"])
cfg = yaml.safe_load((root/"runtime/RUAInfer/configs/lento/a800_8gpu.yaml").read_text())
ep = cfg["endpoints"]
ep["qwen27b"]["model"] = str(model/"Qwen-Lento-1.0")
ep["qwen27b"]["speculative"]["draft_model"] = str(model/"Qwen3.8-27B-DFlash2")
ep["molmo"]["model"] = str(model/"Molmo2-8B")
ep["fastseg"]["options"].update(detector_checkpoint=str(model/"FastSAM-x.pt"),matcher_checkpoint=str(model/"siglip2"))
Path(os.environ["LENTO_CONFIG"]).write_text(yaml.safe_dump(cfg, sort_keys=False))
print("PyTorch", torch.__version__, "CUDA", torch.version.cuda)
PY
python -B benchmarks/official/preset.py "$LENTO_CONFIG"
vla_client_env
python -B - <<'PY'
import importlib.util as u
import rpent.cli.main, ruainfer
for dep in ("libero","rlinf","robosuite","mujoco","ray","bddl","OpenGL","imageio_ffmpeg"):
    if not u.find_spec(dep):
        raise ImportError(dep)
print("Client, simulator and A800 preset ready")
PY
