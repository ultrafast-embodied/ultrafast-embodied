"""Unmodified upstream BF16 reference, solely for independent input/output checks."""

from unittest.mock import patch
import torch
from gr00t.policy.gr00t_policy import Gr00tPolicy
from common import ROOT, CHECKPOINT, CpuIO, noise, read_obs, prompt_of

torch.set_num_threads(4)
with torch.inference_mode():
    policy = Gr00tPolicy("LIBERO_PANDA", str(CHECKPOINT), device="cuda:0")
    io = CpuIO()
    readings = {}
    paths = sorted((ROOT / "inputs/held").glob("*.npz"))
    assert [p.name for p in paths] == [f"t{i:02}_i07_q{q:02}.npz" for i in range(10) for q in (0, 8)]
    for i, path in enumerate(paths):
        obs = read_obs(path)
        seed = 80504 + i
        batch, latent = io.upload(io.prepare(obs), noise(seed))
        with patch("torch.randn", return_value=latent):
            raw = policy.model.get_action(batch)["action_pred"].float().cpu().clone()
        assert raw.shape == (1, 40, 132) and torch.isfinite(raw).all()
        readings[path.name] = dict(
            seed=seed,
            prompt=prompt_of(obs),
            raw=raw,
            gpu_inputs={k: list(v.shape) for k, v in batch.items()},
            decoded={k: torch.from_numpy(v) for k, v in io.decode(raw, obs).items()},
        )
    torch.save(readings, ROOT / "receipts/reference_raw.pt")
    print("Reference requests", len(readings), flush=True)
