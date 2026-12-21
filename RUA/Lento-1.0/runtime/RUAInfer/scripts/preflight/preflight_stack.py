#!/usr/bin/env python3
# Copyright 2026 The RUAInfer Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Live preflight verification for RUAInfer Protocol v1 role endpoints."""

from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import io
import json
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from ruainfer.client import GrounderClient, RUAInferClient, SegmenterClient
from ruainfer.core.roles import ModelRole
from ruainfer.protocol.schemas import PerceiveFrame

PYTHON_TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "python",
            "description": "Execute one Python cell.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
                "additionalProperties": False,
            },
        },
    }
]


def _make_synthetic_rgb(seed: int = 0, size: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), 210, dtype=np.uint8)
    img[120:260, 100:240] = (200, 70, 60)
    img[260:400, 260:400] = (50, 140, 200)
    noise = rng.integers(-4, 5, size=img.shape, dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _encode_png_data_url(rgb: np.ndarray) -> str:
    try:
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(
            "ascii"
        )
    except ImportError:
        import struct
        import zlib

        h, w, _ = rgb.shape
        raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

        def _chunk(tag: bytes, data: bytes) -> bytes:
            return (
                struct.pack("!I", len(data))
                + tag
                + data
                + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)
            )

        png = (
            b"\x89PNG\r\n\x1a\n"
            + _chunk(b"IHDR", struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + _chunk(b"IDAT", zlib.compress(raw))
            + _chunk(b"IEND", b"")
        )
        return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _http_json(
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(
        url, data=data, headers=headers, method="POST" if data else "GET"
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_planner(
    base_url: str,
    *,
    model: str | None = None,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Run OpenAI HTTP ``planner`` health, model listing, and tool-call checks."""
    checks: list[dict[str, Any]] = []
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]

    t0 = time.perf_counter()
    models_resp = _http_json(f"{root}/v1/models", timeout_s=timeout_s)
    model_ids = [
        m.get("id") for m in models_resp.get("data", []) if isinstance(m, dict)
    ]
    chosen_model = model or (model_ids[0] if model_ids else "Qwen/Qwen3.8-27B")
    checks.append(
        {
            "name": "planner_models",
            "passed": bool(model_ids),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "detail": {"models": model_ids},
        }
    )

    img0 = _encode_png_data_url(_make_synthetic_rgb(17))
    img1 = _encode_png_data_url(_make_synthetic_rgb(133))
    body = {
        "model": chosen_model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Call the python tool once to print the first 10 primes."
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": img0}},
                    {"type": "image_url", "image_url": {"url": img1}},
                ],
            }
        ],
        "tools": PYTHON_TOOL_SCHEMA,
        "tool_choice": "auto",
        "temperature": 0.0,
        "max_tokens": 256,
        "stream": False,
    }
    t0 = time.perf_counter()
    comp = _http_json(f"{root}/v1/chat/completions", payload=body, timeout_s=timeout_s)
    dt = round((time.perf_counter() - t0) * 1000.0, 2)
    msg = (comp.get("choices") or [{}])[0].get("message", {})
    tool_calls = msg.get("tool_calls") or []
    code_ok = False
    digest = None
    if tool_calls:
        raw_args = tool_calls[0].get("function", {}).get("arguments", "{}")
        parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        code = parsed.get("code", "")
        if code:
            digest = hashlib.sha256(ast.dump(ast.parse(code)).encode()).hexdigest()[:12]
            code_ok = True
    checks.append(
        {
            "name": "planner_multimodal_tool_call",
            "passed": code_ok,
            "latency_ms": dt,
            "detail": {"ast_digest": digest},
        }
    )
    passed = sum(1 for c in checks if c["passed"])
    return {
        "role": ModelRole.PLANNER.value,
        "endpoint": root,
        "status": "passed" if passed == len(checks) else "failed",
        "passed_checks": passed,
        "total_checks": len(checks),
        "checks": checks,
    }


def check_grounder(
    endpoint: str,
    *,
    codec: str = "auto",
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Run ``grounder.*`` preflight checks using unified ``[x, y]`` coordinates."""
    checks: list[dict[str, Any]] = []
    frame = _make_synthetic_rgb(17)
    with GrounderClient(endpoint, codec=codec, timeout_s=timeout_s) as client:
        t0 = time.perf_counter()
        hz = client.health()
        checks.append(
            {
                "name": "grounder_health",
                "passed": bool(hz.get("ok", hz.get("status") == "ok")),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "detail": hz,
            }
        )

        t0 = time.perf_counter()
        desc = client.describe()
        checks.append(
            {
                "name": "grounder_describe",
                "passed": isinstance(desc, dict) and bool(desc),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "detail": desc,
            }
        )

        t0 = time.perf_counter()
        res = client.ground(frame, "red square", mode="point")
        point_ok = res.found and res.point_xy is not None and len(res.point_xy) == 2
        checks.append(
            {
                "name": "grounder_ground",
                "passed": point_ok,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "detail": {"found": res.found, "point_xy": res.point_xy},
            }
        )

        probe_pt = res.point_xy if res.point_xy is not None else [170.0, 190.0]
        t0 = time.perf_counter()
        ver = client.verify(frame, "red square", probe_pt)
        checks.append(
            {
                "name": "grounder_verify",
                "passed": isinstance(ver.match, bool),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "detail": {"match": ver.match, "confidence": ver.confidence},
            }
        )

    passed = sum(1 for c in checks if c["passed"])
    return {
        "role": ModelRole.GROUNDER.value,
        "endpoint": endpoint,
        "codec": codec,
        "status": "passed" if passed == len(checks) else "failed",
        "passed_checks": passed,
        "total_checks": len(checks),
        "checks": checks,
    }


def check_segmenter(
    endpoint: str,
    *,
    codec: str = "auto",
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Run ``segmenter.*`` preflight checks using unified ``[x, y]`` / ``box_xyxy``."""
    checks: list[dict[str, Any]] = []
    frame0 = _make_synthetic_rgb(17)
    frame1 = _make_synthetic_rgb(133)
    with SegmenterClient(endpoint, codec=codec, timeout_s=timeout_s) as client:
        t0 = time.perf_counter()
        hz = client.health()
        checks.append(
            {
                "name": "segmenter_health",
                "passed": bool(hz.get("ok", hz.get("status") == "ok")),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "detail": hz,
            }
        )

        t0 = time.perf_counter()
        desc = client.describe()
        checks.append(
            {
                "name": "segmenter_describe",
                "passed": isinstance(desc, dict) and bool(desc),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "detail": desc,
            }
        )

        t0 = time.perf_counter()
        perc = client.perceive(
            "preflight-0",
            [
                PerceiveFrame(camera_id="agentview", image=frame0),
                PerceiveFrame(camera_id="wrist", image=frame1),
            ],
        )
        checks.append(
            {
                "name": "segmenter_perceive",
                "passed": perc.observation_id == "preflight-0",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "detail": {
                    "num_masks": len(perc.masks),
                    "num_boxes": len(perc.boxes_xyxy),
                },
            }
        )

        t0 = time.perf_counter()
        seg_text = client.segment(frame0, text_prompt="bowl")
        checks.append(
            {
                "name": "segmenter_segment_text",
                "passed": isinstance(seg_text.found, bool),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "detail": {"found": seg_text.found, "num_masks": len(seg_text.masks)},
            }
        )

        t0 = time.perf_counter()
        seg_point = client.segment(frame0, point_xy=[170.0, 190.0])
        checks.append(
            {
                "name": "segmenter_segment_point",
                "passed": isinstance(seg_point.found, bool),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "detail": {"found": seg_point.found, "num_masks": len(seg_point.masks)},
            }
        )

    passed = sum(1 for c in checks if c["passed"])
    return {
        "role": ModelRole.SEGMENTER.value,
        "endpoint": endpoint,
        "codec": codec,
        "status": "passed" if passed == len(checks) else "failed",
        "passed_checks": passed,
        "total_checks": len(checks),
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for RUAInfer role-based stack preflight."""
    ap = argparse.ArgumentParser(
        description="Preflight verification for RUAInfer Protocol v1 endpoints."
    )
    ap.add_argument("--ruainfer-url", default=None, help="Stack gateway manifest URL")
    ap.add_argument("--planner-url", default=None)
    ap.add_argument("--planner-model", default=None)
    ap.add_argument("--grounder-url", default=None)
    ap.add_argument("--segmenter-url", default=None)
    ap.add_argument("--codec", choices=("auto", "msgpack", "json"), default="auto")
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args(argv)

    planner_url = args.planner_url
    grounder_url = args.grounder_url
    segmenter_url = args.segmenter_url
    planner_model = args.planner_model

    if args.ruainfer_url:
        with RUAInferClient.from_url(
            args.ruainfer_url, timeout_s=args.timeout, codec=args.codec
        ) as sdk:
            m = sdk.manifest
            if not planner_url and m.get_role(ModelRole.PLANNER) is not None:
                ep = m.require_role(ModelRole.PLANNER)
                planner_url = ep.url
                planner_model = planner_model or ep.model_id
            if not grounder_url and m.get_role(ModelRole.GROUNDER) is not None:
                grounder_url = m.require_role(ModelRole.GROUNDER).url
            if not segmenter_url and m.get_role(ModelRole.SEGMENTER) is not None:
                segmenter_url = m.require_role(ModelRole.SEGMENTER).url

    if not any((planner_url, grounder_url, segmenter_url)):
        ap.error(
            "Provide --ruainfer-url or at least one of "
            "--planner-url / --grounder-url / --segmenter-url"
        )

    reports: list[dict[str, Any]] = []
    if planner_url:
        reports.append(
            check_planner(planner_url, model=planner_model, timeout_s=args.timeout)
        )
    if grounder_url:
        reports.append(
            check_grounder(grounder_url, codec=args.codec, timeout_s=args.timeout)
        )
    if segmenter_url:
        reports.append(
            check_segmenter(segmenter_url, codec=args.codec, timeout_s=args.timeout)
        )

    total_passed = sum(r["passed_checks"] for r in reports)
    total_checks = sum(r["total_checks"] for r in reports)
    overall = {
        "status": "passed" if total_passed == total_checks else "failed",
        "passed_checks": total_passed,
        "total_checks": total_checks,
        "roles": reports,
    }
    text = json.dumps(overall, indent=2)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    return 0 if overall["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
