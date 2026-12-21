"""Validate raw GR00T calibration statistics and export only the runtime scales."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

CONFIG = Path(__file__).resolve().parents[1] / "config"


def export(record):
    modules = json.loads((CONFIG / "calibration_libero.json").read_text())["activation_scales"]
    ids = record["samples"]
    if len(ids) != 96 or len(set(ids)) != 96 or ids[0] != "e000_f000000_n0":
        raise ValueError("Expected 96 distinct calibration requests starting with episode 0, frame 0")
    if record["cross_reference"]["sample"]["id"] != ids[0]:
        raise ValueError("Cross-KV must use the first calibration request")
    if record["sample_amax"].keys() != modules.keys() or record["activation_scales"].keys() != modules.keys():
        raise ValueError("Incomplete or unexpected module list")
    scales = {}
    for name, values in record["sample_amax"].items():
        amax = np.asarray(values, dtype=np.float64)
        if amax.shape != (96,) or not np.isfinite(amax).all() or (amax < 0).any():
            raise ValueError(f"Invalid per-request maxima for {name}")
        scale = max(float(np.percentile(amax, 99.9, method="linear")) / 448, 1e-8)
        stored = record["activation_scales"][name]
        if not math.isclose(scale, stored, rel_tol=1e-12):
            raise ValueError(f"Scale does not match per-request maxima for {name}")
        scales[name] = stored
    cross = record["cross_globals"]
    if set(cross) != {"0", "2"} or not all(math.isfinite(x) and x > 0 for x in cross.values()):
        raise ValueError("Expected finite positive Cross-KV scales for text and image tokens")
    return {"sample_count": len(ids), "activation_scales": scales, "cross_globals": cross}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("statistics", type=Path, help="Full offline calibration JSON with per-sample maxima")
    parser.add_argument("output", type=Path, help="New file for the compact runtime table")
    args = parser.parse_args()
    table = export(json.loads(args.statistics.read_text()))
    with args.output.open("x") as f:
        json.dump(table, f, indent=2, allow_nan=False)
        f.write("\n")
