"""Closed-loop LIBERO-10, a resident vendor engine serves batch-one requests from independent simulators."""

import argparse
from collections import deque
from contextlib import ExitStack
import fcntl
import json
from multiprocessing.connection import Connection, wait
import os
from pathlib import Path
import socket
import subprocess
import time
import torch
from common import ROOT, build_backend, actions_matrix, noise, save, read_obs, prompt_of
from data import observation
from bench import raw_result, compare


def simulator():
    env = dict(os.environ)
    env.update(
        MUJOCO_GL="egl",
        PYOPENGL_PLATFORM="egl",
        LIBERO_CONFIG_PATH=str(ROOT / "sim/config"),
        LIBERO_TASK_SUITE="libero_10",
        PYTHONPATH=":".join(str(ROOT / p) for p in ("sim/LIBERO", "sim/deps", "reference")),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    env.pop("LD_PRELOAD", None)
    a, b = socket.socketpair()
    try:
        proc = subprocess.Popen(
            [env["SIM_PYTHON"], "-u", str(Path(__file__).with_name("simulator.py")), str(b.fileno())],
            pass_fds=(b.fileno(),),
            env=env,
        )
    finally:
        b.close()
    return Connection(a.detach()), proc


def close_sim(conn, proc):
    conn.close()
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=("flashrt", "tensorrt", "apxinf"))
    parser.add_argument("task", type=int)
    parser.add_argument("--initial", type=int, nargs="+", default=list(range(50)))
    parser.add_argument("--workers", type=int, default=3)
    a = parser.parse_args()
    assert 0 <= a.task < 10 and len(set(a.initial)) == len(a.initial)
    assert all(0 <= i < 50 for i in a.initial) and 1 <= a.workers <= 6
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    target = ROOT / "reports/episodes" / a.method / f"t{a.task:02d}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.with_suffix(".lock").open("a") as fd, ExitStack() as stack:
        fcntl.flock(fd, fcntl.LOCK_EX)
        previous = json.loads(target.read_text()) if target.exists() else None
        if previous:
            assert previous["method"] == a.method and previous["task"] == a.task
        rows = {r["initial"]: r for r in (previous or {}).get("episodes", [])}
        pending = deque(i for i in a.initial if i not in rows)
        if not pending:
            return
        live = {}
        peers = {}

        def dispatch(conn):
            if not pending:
                conn.send(None)
                return
            initial = pending.popleft()
            seed = 2601 + 100 * a.task + initial
            live[conn] = (initial, seed, noise(seed))
            conn.send((a.task, initial, seed, 720))

        for _ in range(min(len(pending), a.workers)):
            c, p = simulator()
            peers[c] = p
            stack.callback(close_sim, c, p)
            dispatch(c)
        backend = None
        language = None
        started = time.monotonic()
        while live:
            ready = wait(live, timeout=360)
            if not ready:
                raise TimeoutError(f"Simulator exit statuses {[p.poll() for p in peers.values()]}")
            for c in ready:
                init, seed, n = live[c]
                event, *data = c.recv()
                if event == "obs":
                    prompt, images, state = data
                    o = observation(images, state, prompt)
                    if backend is None:
                        backend, ctx = build_backend(a.method, o, n)
                        if hasattr(backend, "close"):
                            stack.callback(backend.close)
                        language = prompt
                        refs = torch.load(
                            ROOT / "receipts/reference_raw.pt", weights_only=True, map_location="cpu"
                        )
                        sample = next(iter(sorted((ROOT / "inputs/held").glob(f"t{a.task:02d}_*.npz"))))
                        check_obs = read_obs(sample)
                        assert prompt_of(check_obs) == prompt
                        expected = refs[sample.name]
                        actual = raw_result(backend, ctx, check_obs, noise(expected["seed"]))
                        check = compare(actual[:, :16, :7], expected["raw"][:, :16, :7])
                        save(
                            ROOT / "probes" / a.method / f"closed_t{a.task:02d}.json",
                            dict(
                                sample=sample.name,
                                seed=expected["seed"],
                                prompt=prompt,
                                entry=getattr(backend, "entry", a.method),
                                check=check,
                            ),
                        )
                    assert prompt == language
                    action = actions_matrix(backend.full(o, n))
                    c.send(action[0, :8])
                else:
                    assert event == "end"
                    name, steps, success = data
                    assert isinstance(success, bool) and 0 < steps <= 720
                    rows[init] = dict(
                        task=a.task, name=name, initial=init, seed=seed, steps=steps, success=success
                    )
                    result = dict(
                        method=a.method,
                        suite="libero_10",
                        task=a.task,
                        prompt=language,
                        entry=getattr(backend, "entry", a.method),
                        precision=getattr(backend, "precision", None),
                        checkpoint="nvidia/GR00T-N1.7-LIBERO/libero_10",
                        sim_limit=720,
                        chunk=8,
                        episodes=[rows[i] for i in sorted(rows)],
                    )
                    save(target, result)
                    print(
                        a.method,
                        a.task,
                        init,
                        steps,
                        int(success),
                        len(rows),
                        round(time.monotonic() - started, 1),
                        flush=True,
                    )
                    del live[c]
                    dispatch(c)
        for p in peers.values():
            if p.wait(timeout=45):
                raise RuntimeError("Simulator exited unsuccessfully")


if __name__ == "__main__":
    main()
