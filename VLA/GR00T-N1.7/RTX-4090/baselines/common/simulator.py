"""Publish live observations from an independent LIBERO task simulator."""

import argparse
import os
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
import torch
from libero.libero import benchmark, get_libero_path
from gr00t.eval.sim.LIBERO.libero_env import LiberoEnv
from data import CAMERAS, FIELDS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("fd", type=int)
    args = p.parse_args()
    conn = Connection(args.fd)
    suite = benchmark.get_benchmark_dict()[os.environ["LIBERO_TASK_SUITE"]]()
    assert suite.n_tasks == 10
    with conn:
        while True:
            req = conn.recv()
            if req is None:
                return
            ti, ii, seed, limit = req
            task = suite.get_task(ti)
            root = get_libero_path("bddl_files")
            env = LiberoEnv(str(Path(root, task.problem_folder, task.bddl_file)), task.language)
            try:
                init = Path(get_libero_path("init_states"), task.problem_folder, task.init_states_file)
                states = torch.load(init, map_location="cpu", weights_only=False)
                assert len(states) == 50, (task.name, len(states))
                env.reset(seed=seed)
                env._env.set_init_state(states[ii])
                for _ in range(10):
                    raw, *_ = env._env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
                obs = env._process_observation(raw)
                done = False
                steps = 0
                success = False
                while steps < limit and not done:
                    images = np.stack([obs["video." + k] for k in CAMERAS])
                    state = np.concatenate([obs["state." + k] for k in FIELDS]).astype(np.float32)
                    conn.send(("obs", task.language, images, state))
                    chunk = conn.recv()
                    for row in chunk[: limit - steps]:
                        obs, _, done, trunc, info = env.step(
                            {"action." + k: np.array([v]) for k, v in zip(FIELDS, row)}
                        )
                        steps += 1
                        success = bool(info["success"])
                        if success or done or trunc:
                            done = True
                            break
                conn.send(("end", task.name, steps, success))
            finally:
                env.close()


if __name__ == "__main__":
    main()
