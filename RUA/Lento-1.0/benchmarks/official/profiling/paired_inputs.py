"""Opt-in LIBERO diagnostics. Install only in RPent and its simulation processes."""

import atexit
from collections import Counter
import hashlib
import hmac
import importlib.machinery as machinery
import json
import os
from pathlib import Path
import random
import sys
from threading import Lock
import uuid

CONTACTS = "components.sim.libero.contacts"
REFERENCES = {
    "robots.libero.lento.observation",
    "robots.libero.observations",
    "components.tools.lento.parallel",
    "components.tools.lento.state_format",
    "rpent.stateless.loop",
    "rpent.stateless.async_observer",
    CONTACTS,
}


class PairedUUID:
    """Scope counters so unrelated Observer requests cannot shift observation IDs."""

    def __init__(self, key, case):
        self.key = key
        self.case = case
        self.counts = Counter()
        self.lock = Lock()
        self.records = []

    def __getattr__(self, name):
        return getattr(uuid, name)

    def uuid4(self):
        frame = sys._getframe(1)
        scope = frame.f_globals["__name__"] + "." + frame.f_code.co_qualname
        if scope.endswith(".ObservationRefs.capture"):
            scope += "." + frame.f_locals["camera"] + "." + frame.f_locals["kind"]
        with self.lock:
            self.counts[scope] += 1
            n = self.counts[scope]
            name = f"{self.case}|{scope}|{n}".encode()
            ident = uuid.UUID(bytes=hmac.digest(self.key, name, "sha256")[:16], version=4)
            row = dict(scope=scope, n=n, uuid=ident.hex)
            self.records.append(row)
            if scope.startswith(CONTACTS + "."):
                emit("contact_ids.jsonl", row)
            return ident


def install_references(ids, modules):
    # Patch module-local bindings, never uuid.uuid4 in the shared standard library.
    class Loader(machinery.SourceFileLoader):
        def exec_module(self, module):
            super().exec_module(module)
            if getattr(module, "uuid", None) is uuid:
                module.uuid = ids
            if getattr(module, "uuid4", None) is uuid.uuid4:
                module.uuid4 = ids.uuid4

    class Hook:
        def find_spec(self, name, path=None, target=None):
            if name not in modules:
                return None
            spec = machinery.PathFinder.find_spec(name, path)
            if spec and isinstance(spec.loader, machinery.SourceFileLoader):
                spec.loader = Loader(name, spec.origin)
            return spec

    sys.meta_path.insert(0, Hook())


def emit(name, record):
    with (Path(os.environ["LENTO_TRACE_DIR"]) / name).open("a") as stream:
        stream.write(json.dumps(record, default=lambda v: v.tolist()) + "\n")


def install_reset_trace(reference):
    monitor = sys.monitoring
    tool_id = 3
    resets = [] if reference is None else list(map(json.loads, reference.read_text().splitlines()))
    sequence = 0

    def is_reset(code):
        return code.co_qualname == "Robot.reset" and code.co_filename.endswith(
            "/robosuite/robots/robot.py"
        )

    def start(code, offset):
        nonlocal sequence
        if not is_reset(code):
            return monitor.DISABLE
        args = sys._getframe(1).f_locals
        rng = args.get("rng")
        if rng is None:
            return
        deterministic = args["deterministic"]
        if reference is not None:
            if sequence >= len(resets) or resets[sequence]["deterministic"] != deterministic:
                raise RuntimeError("Simulation reset sequence differs from reference")
            rng.bit_generator.state = resets[sequence]["state"]
        sequence += 1
        emit("reset_rng.jsonl", dict(n=sequence, replay=reference is not None,
             deterministic=deterministic, state=rng.bit_generator.state))

    def end(code, offset, value):
        if not is_reset(code):
            return monitor.DISABLE
        args = sys._getframe(1).f_locals
        emit("reset_noise.jsonl", dict(deterministic=args["deterministic"],
             settings=args["self"].initialization_noise, noise=args.get("noise"),
             qpos=args.get("init_qpos")))

    monitor.use_tool_id(tool_id, "paired-lento")
    monitor.register_callback(tool_id, monitor.events.PY_START, start)
    monitor.register_callback(tool_id, monitor.events.PY_RETURN, end)
    monitor.set_events(tool_id, monitor.events.PY_START | monitor.events.PY_RETURN)


def planner_digest(obj):
    def digest(content):
        return hashlib.sha256(content.encode()).hexdigest()

    messages = obj["messages"]
    body = json.dumps([messages, obj["tools"]], ensure_ascii=False, sort_keys=True)
    images = [
        digest(part["image_url"]["url"])
        for message in messages if isinstance(message["content"], list)
        for part in message["content"] if part.get("type") == "image_url"
    ]
    return dict(body=digest(body), images=images)


def trace_planner(ids):
    import httpx
    import httpx2

    pending = []

    def tap(client):
        send = client.send

        async def capture(self, request, *args, **kwargs):
            if (request.method == "POST" and "chat/completions" in request.url.path
                    and b'"tools"' in request.content):
                pending.append(request.content)
            return await send(self, request, *args, **kwargs)

        client.send = capture

    for client in {httpx.AsyncClient, httpx2.AsyncClient}:
        tap(client)

    # Keep hashing and log I/O outside the planning intervals.
    @atexit.register
    def dump():
        for raw in pending:
            obj = json.loads(raw)
            if obj.get("tools"):
                emit("planner_hashes.jsonl", planner_digest(obj))
        for row in ids.records:
            emit("uuid.jsonl", row)


def seed_observations(cli, sim):
    """Seed live simulation inputs and observation labels without replaying any state."""
    import numpy as np

    seed = int(os.environ["SEED"])
    case = f"libero_10-t{int(os.environ['TASK'])}-s{seed}"
    random.seed(seed)
    np.random.seed(seed % (2**32))
    if sim:
        os.environ["PAIR_SIM_PARENT"] = "1"
    ids = PairedUUID(b"step-v1", case)
    install_references(ids, {"robots.libero.lento.observation"} if cli else {CONTACTS})
    if cli:
        emit("protocol.json", dict(protocol="step-v1", case=case, replay=False))


def install(cli, sim):
    import numpy as np

    case = os.environ["LENTO_UUID_CASE"]
    key = Path(os.environ["LENTO_UUID_PAIR"]).read_bytes()
    seed = int(case.split("-s")[-1])
    random.seed(seed)
    np.random.seed(seed)
    if sim:
        os.environ["PAIR_SIM_PARENT"] = "1"
    ids = PairedUUID(key, case)
    install_references(ids, REFERENCES if cli else {CONTACTS})
    if cli:
        trace_planner(ids)
    else:
        source = os.getenv("LENTO_RESET_REFERENCE")
        install_reset_trace(Path(source) if source else None)
