"""Use the upstream FlashRT aux capture hooks on independent LIBERO procedural frames."""

import importlib.util
from pathlib import Path
import os
import torch
from common import ROOT, CHECKPOINT, CpuIO, read_obs, prompt_of
from gr00t.policy.gr00t_policy import Gr00tPolicy

p = Path(os.environ["FLASHRT_SOURCE"]) / "tests/_helpers/groot_n17/capture_aux_multi.py"
spec = importlib.util.spec_from_file_location("flashrt_aux_capture", p)
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)
torch.set_num_threads(4)
with torch.inference_mode():
    policy = Gr00tPolicy("LIBERO_PANDA", str(CHECKPOINT), device="cuda:0")
    io = CpuIO()
    captures = ROOT / "flashrt/calibration"
    captures.mkdir(exist_ok=True)
    for ti in range(10):
        target = captures / f"t{ti:02d}.pt"
        if target.exists():
            continue
        records = []
        for i, path in enumerate(sorted((ROOT / "inputs/calibration").glob(f"t{ti:02d}_*.npz"))):
            obs = read_obs(path)
            batch = io.prepare(obs)
            captured = {}
            state = helper._install_hooks(policy, captured)
            try:
                torch.manual_seed(901000 + ti * 20 + i)
                policy.get_action(obs)
            finally:
                helper._restore_hooks(state)
            keys = (
                "visual_pos_masks",
                "rope_cos",
                "rope_sin",
                "llm_input_embeds",
                "pixel_features",
                "grid_thw",
                "initial_noise",
            )
            aux = {k: captured[k] for k in keys}
            aux["state_input"] = batch["state"].clone()
            aux["input_ids"] = batch["input_ids"].clone()
            records.append(dict(aux=aux, prompt=prompt_of(obs), source=path.name))
        assert len(records) == 8
        torch.save(records, target.with_suffix(".tmp"))
        target.with_suffix(".tmp").replace(target)
        print("captured", ti, len(records), flush=True)
