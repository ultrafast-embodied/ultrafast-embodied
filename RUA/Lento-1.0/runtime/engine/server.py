"""Serve the local TP8 implementation behind RUAInfer's LIBERO role protocols."""

import json
import os
import signal
import sys
import threading
import time
import traceback
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from chat import MODEL, unpack, completion
from models import Dynamic, Map, Points, torch
from rolling import BLOCK, BUCKET, CHUNK, PREFILL_LAYOUTS, Rolling
from shared import Shared
from ruainfer.core.config import ModelConfig
from ruainfer.core.manifest import RoleEndpoint, StackManifest
from ruainfer.core.roles import ModelRole
from ruainfer.gateways.grounder import GrounderGateway
from ruainfer.gateways.segmenter import SegmenterGateway
from ruainfer.media.image_io import decode_image_rgb
from ruainfer.media.shm_store import get_default_shm_store
from ruainfer.orchestrator.launcher import ManifestHttpServer

HOST = "127.0.0.1"
WORK = Path(os.environ["WORK"])


class Runtime:
    def __init__(self, stack):
        # Keep the 8192 output budget and reserve a speculative decode block.
        self.model = Dynamic(context=65280, capacity=8192)
        stack.callback(self.model.close)
        grounder = Points()
        stack.callback(grounder.close)
        self.seg = Map()
        stack.callback(self.seg.adapter.close)
        integrated = os.getenv("LENTO_INTEGRATED") == "1"
        self.recorder = None
        if integrated and os.getenv("LENTO_RECORD_PREVIEW") == "1":
            from preview_replay import Recorder

            self.recorder = Recorder(WORK / "fixed.json")
            stack.callback(self.recorder.save)
        # Give all eight Observer ranks the same priority, including staging
        # and device-launched decode. Planner stays on its normal streams.
        self.observer = self.model.observer_engine(priority=-1 if integrated else 0)
        stack.callback(self.observer.close)
        chunks = (CHUNK,)
        if integrated:
            self.observer.buckets = (1536, 1792, 2048, 2304, 2560, 2816, 3072, 4096, 8192)
            chunks = range(CHUNK - BUCKET + BLOCK, CHUNK + 1, BLOCK)
        self.rolling = Rolling(self.model, window=56832, chunks=chunks)
        from gap_rope import prepare
        prepare(self.model, 16)
        prepare(self.observer, self.observer.grid_side)
        self.shared = Shared(self.seg, grounder)
        self.log = stack.enter_context((WORK / "requests.jsonl").open("x", buffering=1))
        self.a800 = None
        if integrated and os.getenv("LENTO_A800_OPT", "0") == "1":
            from prefill.runtime import OptimizedRuntime

            self.a800 = OptimizedRuntime(self)
        self.warmup()
        self.integrated = None
        if integrated:
            from integrated import Integrated

            self.integrated = Integrated(self, stack)
            if self.a800 is not None:
                self.a800.prepare_molmo()

    def warmup(self):
        # Filtering clutter in the A800 preset shortens the context. After
        # prefix reuse and preview, even a 10k prompt may need only 1k rows.
        self.rolling.warmup(PREFILL_LAYOUTS)
        views = [Image.new("RGB", (self.observer.image_side,) * 2) for _ in range(4)]
        msgs = [
            dict(
                role="user",
                content=[dict(type="image") for _ in views]
                + [dict(type="text", text="Observe.")],
            )
        ]
        for size in self.observer.buckets[:-1]:
            self.observer.chat(msgs, views, limit=1, window=8192, warm_rows=size)

    def record(self, role, start, **kwargs):
        row = dict(
            role=role, start=start, ms=(time.perf_counter() - start) * 1000, **kwargs
        )
        self.log.write(json.dumps(row, default=str) + "\n")

    def chat(self, body, *, post_act=False):
        start = time.perf_counter()
        if self.recorder is not None:
            self.recorder.chat(start, body)
        messages, views, tools, limit = unpack(body)
        cached = 0
        if tools:
            if self.integrated:
                self.integrated.finish_preview()
            with self.model.lock:
                # RPC has no device handles. Reuse only an exact image pair in camera order.
                sh = self.shared
                resident = (
                    len(sh.frames) == 2
                    and len(sh.gpu) == 2
                    and all(
                        (im is f.rgb or np.array_equal(im, f.rgb)) for im, f in zip(views, sh.frames)
                    )
                )
                text, n, k, stats = self.rolling.chat(
                    messages,
                    sh.gpu if resident else views,
                    tools,
                    limit=limit,
                )
                cached = int(stats["cached_input_tokens"])
                self.record(
                    "planner",
                    start,
                    n=n,
                    k=k,
                    cached=cached,
                    resident=resident,
                    frame_ref=all(isinstance(im, np.ndarray) for im in views),
                    graph_rows=stats["graph_rows"],
                    captured=stats["captured"],
                    preview=stats.get("preview"),
                    total_language_ms=stats["total_language_ms"],
                    language_ms=stats["language_ms"],
                    first_ms=stats["first_ms"],
                    last_ms=stats["last_ms"],
                    proposed=stats["proposed"],
                    accepted=stats["accepted"],
                )
        else:
            with self.observer.lock:
                text, n, k = self.observer.chat(
                    messages, views, limit=limit, window=8192, post_act=post_act
                )
                self.record(
                    "observer",
                    start,
                    n=n,
                    k=k,
                    digest=__import__('hashlib').sha256(text.encode()).hexdigest(),
                    proposed=self.observer.stats.get('proposed'),
                    accepted=self.observer.stats.get('accepted'),
                    image_side=self.observer.image_side,
                    frame_refs=sum(
                        p.get("image_url", {}).get("url", "").startswith("ruainfer://lento-observer/")
                        for m in body["messages"] if isinstance(m["content"], list) for p in m["content"]
                    ),
                    visual_tokens=len(views) * self.observer.image_tokens,
                    encoder_hits=self.observer.stats["encoder_hits"],
                    early_views=self.observer.stats.get("early_views", 0),
                    graph_rows=self.observer.stats["graph_rows"],
                    first_ms=self.observer.stats["first_ms"],
                    device_begin_ns=self.observer.stats["device_begin_ns"],
                    device_duration_ns=self.observer.stats["device_duration_ns"],
                )
        return completion(text, n, k, cached, planner=bool(tools), limit=limit)


class Role:
    def __init__(self, runtime):
        self.rt = runtime
        self.config = ModelConfig(
            role=self.role, model_id=self.model_id, engine="ultrafast"
        )

    def health(self):
        return dict(
            ok=True,
            loaded=True,
            role=self.role.value,
            adapter="ultrafast",
            model_id=self.model_id,
        )

    def describe(self):
        return dict(self.health(), capabilities=list(self.capabilities))


class LocalGrounderGateway(GrounderGateway):
    def ground(self, image=None, query="", *, mode="manipulation", frame_ref=None, **kwargs):
        if isinstance(frame_ref, str) and frame_ref.startswith("ruainfer://lento-ground/"):
            if mode != "surface" or image is not None:
                raise ValueError("Conflicting ground request")
            from gap_cache import FRAMES
            image = FRAMES.ground_image(frame_ref)
            frame_ref = None
        return super().ground(image, query, mode=mode, frame_ref=frame_ref, **kwargs)


class Grounder(Role):
    role = ModelRole.GROUNDER
    model_id = "Molmo2-8B"
    capabilities = ("ground", "ground_surface", "point_xy")

    def ground(self, image, query, *, mode):
        start = time.perf_counter()
        rgb = decode_image_rgb(image)
        if mode != "surface" or rgb.shape != (512, 512, 3):
            raise ValueError("Expected a LIBERO 512px surface query")
        with self.rt.model.lock:
            result = self.rt.shared.ground_surface(rgb, query)
            self.rt.record("grounder", start, found=result.found,
                           frame_ref=any(image is f.rgb for f in self.rt.shared.frames))
        return dict(vars(result), mode=mode)


class Segmenter(Role):
    role = ModelRole.SEGMENTER
    model_id = "FastSAM-x+SigLIP2"
    capabilities = ("perceive", "segment", "category_batch", "mask_rle")

    def perceive(self, observation_id, frames):
        start = time.perf_counter()
        camera_frames = [
            SimpleNamespace(
                camera=f["camera"],
                rgb=decode_image_rgb(f["rgb"]),
                observation_id=observation_id,
            )
            for f in frames
        ]
        with self.rt.model.lock, torch.cuda.device(7):

            def invoke(_):
                result = self.rt.seg.adapter.perceive(observation_id, frames)
                return result["frames"], result["stats"]

            raw = self.rt.shared.perceive(camera_frames, device_map=invoke)
            self.rt.record("segmenter", start, backend=raw[1].get("runtime"))
            return dict(observation_id=observation_id, frames=raw[0], stats=raw[1])

    def segment(self, *args, **kwargs):
        with self.rt.model.lock, torch.cuda.device(7):
            self.rt.shared.clear()
            return self.rt.seg.adapter.segment(*args, **kwargs)


class ChatHandler(BaseHTTPRequestHandler):
    wbufsize = 16384
    disable_nagle_algorithm = True
    def log_message(self, *args):
        pass

    def reply(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            return self.reply(200, {"ok": True})
        if self.path == "/v1/models":
            return self.reply(
                200,
                dict(
                    object="list",
                    data=[dict(id=MODEL, object="model", owned_by="local", created=0)],
                ),
            )
        self.reply(404, {})

    def do_POST(self):
        internal = self.path.startswith("/internal/") and getattr(
            self.server.runtime, "integrated", None
        )
        if not internal and self.path != "/v1/chat/completions":
            return self.reply(404, {})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 32 * 1024 * 1024:
                raise ValueError("Bad completion payload length")
            if internal:
                raw = bytearray(length)
                if self.rfile.readinto(raw) != length:
                    raise ValueError("Incomplete frame")
                result = internal.dispatch(self.path.removeprefix("/internal/"), raw)
            else:
                body = json.loads(self.rfile.read(length))
                result = self.server.runtime.chat(
                    body, post_act=self.headers.get("X-Lento-Observer-Mode") == "post_act"
                )
        except Exception as exc:
            traceback.print_exc()
            return self.reply(
                400 if isinstance(exc, ValueError) else 500,
                dict(error=dict(message=str(exc), type=type(exc).__name__)),
            )
        self.reply(200, result)


def segmenter_gateway(adapter, *, host, port):
    # A response may contain more masks than the upstream rotating arena
    # has slots. Inline binary arrays cannot overwrite earlier masks.
    return SegmenterGateway(adapter, host=host, port=port, enable_shm_responses=False)


def serve():
    stop = threading.Event()

    def shutdown(*_):
        stop.set()

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    with ExitStack() as stack:
        get_default_shm_store()
        runtime = Runtime(stack)
        if "vllm" in sys.modules:
            raise RuntimeError("Unexpected vLLM import in local runtime")
        chat = stack.enter_context(ThreadingHTTPServer((HOST, 26793), ChatHandler))
        chat.runtime = runtime
        threading.Thread(target=chat.serve_forever, daemon=True).start()
        stack.callback(chat.shutdown)
        qwen = RoleEndpoint(
            url="http://127.0.0.1:26793/v1",
            protocol="openai_http",
            model_id=MODEL,
            capabilities=("chat_completions", "tool_calling", "vision"),
            endpoint_id="qwen27b",
            api="openai",
        )
        roles = {"planner": qwen, "observer": qwen}
        for cls, gateway, port, name in [
            (Grounder, LocalGrounderGateway, 28320, "molmo"),
            (Segmenter, segmenter_gateway, 29324, "fastseg"),
        ]:
            adapter = cls(runtime)
            srv = stack.enter_context(gateway(adapter, host=HOST, port=port))
            role = adapter.role.value
            roles[role] = RoleEndpoint(
                url=srv.url,
                protocol="role_rpc",
                model_id=adapter.model_id,
                capabilities=adapter.capabilities,
                endpoint_id=name,
                api=role,
                extra={"adapter": "ultrafast"},
            )
        manifest = StackManifest(
            stack="lento-integrated" if runtime.integrated else "lento-ultrafast",
            hardware="A800-TP8",
            roles=roles,
        )
        stack.enter_context(
            ManifestHttpServer(
                manifest,
                host=HOST,
                port=8080,
                on_shutdown=shutdown,
                auto_stop_on_shutdown=False,
            )
        )
        print("Ultrafast roles ready", flush=True)
        stop.wait()


if __name__ == "__main__":
    serve()
