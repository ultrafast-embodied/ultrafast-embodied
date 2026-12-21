"""Trace the RPent CLI. Instrument simulation resets only in paired diagnostics."""

import os
import sys
import traceback

if os.getenv("LENTO_TRACE_DIR"):
    cli = sys.orig_argv[1:3] == ["-m", "rpent.cli.main"] and "--robot" in sys.orig_argv
    sim = any(v.endswith("/components/sim/libero/env_server.py") for v in sys.orig_argv)
    worker = os.getenv("PAIR_SIM_PARENT") and "--multiprocessing-fork" in sys.orig_argv
    try:
        if os.getenv("LENTO_OBSERVER_PROTOCOL") == "step-v1" and (cli or sim or worker):
            from paired_inputs import seed_observations

            seed_observations(cli, sim)
        elif os.getenv("LENTO_UUID_PAIR") and (cli or sim or worker):
            from paired_inputs import install

            install(cli, sim)
        if cli:
            from boundaries import main_trace

            main_trace()
    except Exception:
        # Python normally swallows sitecustomize failures, invalidating the comparison.
        traceback.print_exc()
        raise SystemExit(78)
