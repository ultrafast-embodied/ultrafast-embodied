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

"""Latency benchmark for RUAInfer ``grounder.*`` and ``segmenter.*`` role endpoints."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

from ruainfer.client import GrounderClient, RUAInferClient, SegmenterClient
from ruainfer.core.roles import ModelRole
from ruainfer.protocol.schemas import PerceiveFrame


def _make_pair(size: int = 512) -> tuple[np.ndarray, np.ndarray]:
    cam0 = np.full((size, size, 3), 210, dtype=np.uint8)
    cam0[140:260, 120:240] = (190, 50, 45)
    cam0[250:370, 280:400] = (40, 110, 195)
    cam1 = np.full((size, size, 3), 195, dtype=np.uint8)
    cam1[160:320, 160:320] = (55, 165, 80)
    return cam0, cam1


def _summarize(values_ms: list[float]) -> dict[str, float]:
    ordered = sorted(values_ms)
    n = len(ordered)
    if n == 0:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0}
    return {
        "mean_ms": round(statistics.mean(ordered), 3),
        "p50_ms": round(ordered[n // 2], 3),
        "p95_ms": round(ordered[min(n - 1, int(0.95 * (n - 1)))], 3),
        "min_ms": round(ordered[0], 3),
    }


def bench_grounder(
    endpoint: str,
    *,
    codec: str = "auto",
    runs: int = 12,
    warmup: int = 3,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Benchmark ``grounder.ground`` cold and cached single-frame latency."""
    cam0, _ = _make_pair()
    cold_ms: list[float] = []
    cached_ms: list[float] = []
    with GrounderClient(endpoint, codec=codec, timeout_s=timeout_s) as client:
        for _ in range(warmup):
            client.ground(cam0, "the red bowl", mode="point")

        for i in range(runs):
            frame = cam0.copy()
            frame[0, 0, 0] = np.uint8((i + 17) % 255)
            t0 = time.perf_counter()
            client.ground(frame, "the red bowl", mode="point")
            cold_ms.append((time.perf_counter() - t0) * 1000.0)

        for _ in range(runs):
            t0 = time.perf_counter()
            client.ground(cam0, "the red bowl", mode="point")
            cached_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "role": "grounder",
        "endpoint": endpoint,
        "codec": codec,
        "single_cold": _summarize(cold_ms),
        "single_cached": _summarize(cached_ms),
    }


def bench_segmenter(
    endpoint: str,
    *,
    codec: str = "auto",
    runs: int = 12,
    warmup: int = 3,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Benchmark ``segmenter.perceive`` (1-cam & 2-cam) and ``segmenter.segment``."""
    cam0, cam1 = _make_pair()
    single_ms: list[float] = []
    dual_ms: list[float] = []
    seg_text_ms: list[float] = []
    seg_point_ms: list[float] = []
    with SegmenterClient(endpoint, codec=codec, timeout_s=timeout_s) as client:
        for _ in range(warmup):
            client.perceive(
                "warmup",
                [
                    PerceiveFrame(camera_id="agentview", image=cam0),
                    PerceiveFrame(camera_id="wrist", image=cam1),
                ],
            )

        for i in range(runs):
            t0 = time.perf_counter()
            client.perceive(
                f"s-{i}", [PerceiveFrame(camera_id="agentview", image=cam0)]
            )
            single_ms.append((time.perf_counter() - t0) * 1000.0)

        for i in range(runs):
            t0 = time.perf_counter()
            client.perceive(
                f"d-{i}",
                [
                    PerceiveFrame(camera_id="agentview", image=cam0),
                    PerceiveFrame(camera_id="wrist", image=cam1),
                ],
            )
            dual_ms.append((time.perf_counter() - t0) * 1000.0)

        for _ in range(runs):
            t0 = time.perf_counter()
            client.segment(cam0, text_prompt="bowl")
            seg_text_ms.append((time.perf_counter() - t0) * 1000.0)

        for _ in range(runs):
            t0 = time.perf_counter()
            client.segment(cam0, point_xy=[180.0, 200.0])
            seg_point_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "role": "segmenter",
        "endpoint": endpoint,
        "codec": codec,
        "single_cam_perceive": _summarize(single_ms),
        "dual_cam_perceive": _summarize(dual_ms),
        "segment_prompt": _summarize(seg_text_ms),
        "segment_point": _summarize(seg_point_ms),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for grounder/segmenter role RPC benchmarks."""
    ap = argparse.ArgumentParser(description="Benchmark RUAInfer perception roles.")
    ap.add_argument("--ruainfer-url", default=None)
    ap.add_argument("--grounder-url", default=None)
    ap.add_argument("--segmenter-url", default=None)
    ap.add_argument(
        "--service", choices=("grounder", "segmenter", "both"), default="both"
    )
    ap.add_argument("--codec", choices=("auto", "msgpack", "json"), default="auto")
    ap.add_argument("--runs", type=int, default=12)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args(argv)

    grounder_url = args.grounder_url
    segmenter_url = args.segmenter_url
    if args.ruainfer_url:
        with RUAInferClient.from_url(
            args.ruainfer_url, timeout_s=args.timeout, codec=args.codec
        ) as sdk:
            if not grounder_url and sdk.manifest.get_role(ModelRole.GROUNDER):
                grounder_url = sdk.manifest.require_role(ModelRole.GROUNDER).url
            if not segmenter_url and sdk.manifest.get_role(ModelRole.SEGMENTER):
                segmenter_url = sdk.manifest.require_role(ModelRole.SEGMENTER).url

    results: list[dict[str, Any]] = []
    if args.service in ("grounder", "both") and grounder_url:
        results.append(
            bench_grounder(
                grounder_url,
                codec=args.codec,
                runs=args.runs,
                warmup=args.warmup,
                timeout_s=args.timeout,
            )
        )
    if args.service in ("segmenter", "both") and segmenter_url:
        results.append(
            bench_segmenter(
                segmenter_url,
                codec=args.codec,
                runs=args.runs,
                warmup=args.warmup,
                timeout_s=args.timeout,
            )
        )

    if not results:
        ap.error("No target role URLs resolved for selected --service")

    text = json.dumps({"results": results}, indent=2)
    print(text)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
