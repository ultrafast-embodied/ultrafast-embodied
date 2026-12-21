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

"""Config-driven Role Worker entrypoint for non-OpenAI RUAInfer endpoints."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ruainfer.config.loader import load_config
from ruainfer.config.schema import EndpointConfig
from ruainfer.core.config import (
    ModelConfig,
    QuantizationConfig,
    SpeculativeConfig,
)
from ruainfer.core.errors import ConfigError
from ruainfer.core.roles import parse_role
from ruainfer.gateways.base import create_gateway
from ruainfer.media.shm_store import get_default_shm_store
from ruainfer.models.registry import create_adapter
from ruainfer.orchestrator.supervisor import watch_parent_death

logger = logging.getLogger("ruainfer.endpoint.role_worker")


def endpoint_to_model_config(
    ep: EndpointConfig,
    *,
    port_override: int | None = None,
) -> ModelConfig:
    """Translate a v3 ``EndpointConfig`` into an internal adapter ``ModelConfig``.

    Args:
        ep: Validated v3 endpoint configuration.
        port_override: Optional resolved port when ``ep.port`` is ``None``.

    Returns:
        Internal ``ModelConfig`` consumed by ``ModelAdapter`` implementations.

    Raises:
        ConfigError: If ``ep`` is not a ``role_worker`` endpoint or lacks ``api``.
    """
    if ep.backend != "role_worker":
        raise ConfigError(
            f"role_worker requires backend='role_worker', got {ep.backend!r}"
        )
    if ep.api is None:
        raise ConfigError("role_worker endpoint requires a non-empty 'api'")
    role = parse_role(ep.api)
    runtime = ep.runtime or "vllm"
    engine_name = "pytorch" if runtime in ("torch", "pytorch") else runtime

    spec_cfg = SpeculativeConfig()
    if ep.speculative is not None:
        spec_extra: dict[str, Any] = {}
        if ep.speculative.draft_sample_method is not None:
            spec_extra["draft_sample_method"] = ep.speculative.draft_sample_method
        if ep.speculative.draft_tp is not None:
            spec_extra["draft_tensor_parallel_size"] = ep.speculative.draft_tp
        if ep.speculative.prompt_lookup_min is not None:
            spec_extra["prompt_lookup_min"] = ep.speculative.prompt_lookup_min
        if ep.speculative.prompt_lookup_max is not None:
            spec_extra["prompt_lookup_max"] = ep.speculative.prompt_lookup_max
        spec_cfg = SpeculativeConfig(
            enabled=ep.speculative.enabled,
            method=ep.speculative.method,
            draft_model=ep.speculative.draft_model,
            num_speculative_tokens=ep.speculative.num_tokens,
            extra=spec_extra,
        )
    elif ep.adapter == "molmo" and engine_name == "vllm":
        molmo_plugin = next(
            (p for p in ep.plugins if p.enabled and p.name == "molmo_point_ngram"),
            None,
        )
        env_enabled = (
            os.environ.get("RUAINFER_MOLMO_POINT_NGRAM") == "1"
            or ep.env.get("RUAINFER_MOLMO_POINT_NGRAM") == "1"
        )
        if env_enabled or molmo_plugin is not None:
            plugin_opts = molmo_plugin.options if molmo_plugin is not None else {}
            spec_cfg = SpeculativeConfig(
                enabled=True,
                method="point_ngram",
                num_speculative_tokens=int(plugin_opts.get("num_tokens", 7)),
                extra={
                    "prompt_lookup_min": int(plugin_opts.get("prompt_lookup_min", 2)),
                    "prompt_lookup_max": int(plugin_opts.get("prompt_lookup_max", 3)),
                },
            )

    quant_cfg = QuantizationConfig()
    if ep.quantization is not None:
        quant_extra = {"four_six_nvfp4": True} if ep.quantization.four_six_nvfp4 else {}
        quant_cfg = QuantizationConfig(
            method=ep.quantization.method,
            kv_cache_dtype=ep.quantization.kv_cache_dtype,
            ssm_cache_dtype=ep.quantization.ssm_cache_dtype,
            extra=quant_extra,
        )

    merged_args: dict[str, Any] = dict(ep.args)
    merged_args.update(ep.options)
    if ep.enforce_eager:
        merged_args.setdefault("enforce_eager", True)

    resolved_port = (
        port_override
        if port_override is not None
        else (ep.port if ep.port is not None else 8000)
    )
    return ModelConfig(
        role=role,
        model_id=ep.model,
        adapter=ep.adapter,
        engine=engine_name,
        host=ep.host,
        port=int(resolved_port),
        unix_socket=ep.unix_socket,
        gpus=list(ep.gpus),
        tensor_parallel_size=ep.tp,
        data_parallel_size=ep.dp,
        gpu_memory_utilization=ep.gpu_memory_utilization,
        max_model_len=ep.max_model_len,
        max_num_seqs=ep.max_num_seqs or 8,
        max_num_batched_tokens=ep.max_num_batched_tokens,
        dtype=ep.dtype,
        enable_prefix_caching=ep.enable_prefix_caching,
        enable_cuda_graph=ep.enable_cuda_graph,
        mps_thread_percentage=(
            ep.mps.active_thread_percentage if ep.mps is not None else None
        ),
        speculative=spec_cfg,
        quantization=quant_cfg,
        capabilities=list(ep.capabilities),
        engine_args=merged_args,
        env=dict(ep.env),
    )


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for ``python -m ruainfer.endpoint.role_worker``."""
    parser = argparse.ArgumentParser(
        prog="ruainfer-role-worker",
        description="Serve a single RUAInfer v3 role_worker endpoint.",
    )
    parser.add_argument("--endpoint", type=str, required=True)
    parser.add_argument("--api", type=str, default=None)
    parser.add_argument("--adapter", type=str, default=None)
    parser.add_argument("--runtime", type=str, default="vllm")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--unix-socket", type=str, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--parent-watch", action="store_true")
    return parser


def resolve_endpoint_model_config(args: argparse.Namespace) -> ModelConfig:
    """Resolve a ``ModelConfig`` from ``--config`` or direct CLI flags.

    Args:
        args: Parsed CLI namespace.

    Returns:
        Resolved ``ModelConfig`` for adapter and gateway initialization.

    Raises:
        ConfigError: If required endpoint or CLI parameters are missing.
    """
    if args.config is not None:
        cfg = load_config(args.config)
        ep = cfg.endpoints.get(args.endpoint)
        if ep is None:
            raise ConfigError(
                f"endpoint {args.endpoint!r} is not defined in {args.config}"
            )
        return endpoint_to_model_config(ep, port_override=args.port)

    if not args.api or not args.adapter or not args.model:
        raise ConfigError(
            "role_worker requires --config <yaml> or explicit --api, --adapter, and --model"
        )
    ep = EndpointConfig(
        model=args.model,
        backend="role_worker",
        api=args.api,
        adapter=args.adapter,
        runtime=args.runtime,
        host=args.host,
        port=args.port,
        unix_socket=args.unix_socket,
    )
    return endpoint_to_model_config(ep, port_override=args.port)


def main(argv: Sequence[str] | None = None) -> int:
    """Run a single ``role_worker`` endpoint process."""
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    parser = build_parser()
    args, _unknown = parser.parse_known_args(list(argv) if argv is not None else None)

    model_cfg = resolve_endpoint_model_config(args)
    # Initialize default /dev/shm media store so zero-copy mmap refs resolve cleanly.
    get_default_shm_store()

    adapter = create_adapter(model_cfg)
    adapter.load()
    gateway = create_gateway(adapter)
    stop_event = threading.Event()

    def _request_stop(*_: Any) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    if args.parent_watch:
        watch_parent_death(_request_stop)

    with gateway:
        logger.info(
            "Endpoint %r (%s/%s) listening on %s",
            args.endpoint,
            model_cfg.role.value,
            adapter.adapter_name,
            gateway.url,
        )
        print(
            f"RUAInfer endpoint {args.endpoint!r} ({model_cfg.role.value}) "
            f"listening on {gateway.url}",
            flush=True,
        )
        while not stop_event.is_set():
            stop_event.wait(timeout=0.5)

    adapter.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
