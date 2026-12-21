"""Freeze the exact standard LIBERO reset states before launching either service."""

import hashlib
import json
from pathlib import Path
import sys


def manifest(suite):
    import numpy as np

    rows = []
    offset = 0
    for task in range(10):
        states = suite.get_task_init_states(task)
        name = suite.get_task(task).language
        for seed in range(5):
            state = np.ascontiguousarray(states[seed])
            rows.append(
                dict(
                    task=task,
                    seed=seed,
                    reset_id=offset + seed,
                    name=name,
                    state_sha256=hashlib.sha256(state.tobytes()).hexdigest(),
                )
            )
        if len({row["state_sha256"] for row in rows[-5:]}) != 5:
            raise ValueError(f"Duplicate initial states for task {task}")
        offset += len(states)
    return rows


def write_or_verify(path, rows):
    if path.exists():
        if json.loads(path.read_text()) != rows:
            raise ValueError(f"Initial states changed since {path} was recorded")
        return
    with path.open("x") as f:
        json.dump(rows, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    from rlinf.envs.sim.libero.utils import benchmark

    suite = benchmark.get_benchmark("libero_10")()
    write_or_verify(Path(sys.argv[1]), manifest(suite))
