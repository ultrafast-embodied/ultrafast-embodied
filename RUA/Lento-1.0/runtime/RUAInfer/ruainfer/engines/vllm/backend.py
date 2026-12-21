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

"""vLLM 0.28.0 engine backend supporting A800 (SM80), H100 (SM90), and B300 (SM103a)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import ClassVar

from ruainfer.core.config import HardwareConfig, ModelConfig
from ruainfer.core.errors import ConfigError
from ruainfer.core.roles import ModelRole
from ruainfer.engines.base import (
    EngineBackend,
    EngineLaunchSpec,
    _apply_mps_env,
    build_role_worker_command,
)
from ruainfer.engines.registry import register_engine
from ruainfer.engines.vllm.worker_hooks import (
    apply_worker_isolation_env,
    build_compilation_config,
    build_speculative_config,
)

_HOPPER_WORKER_EXT = (
    "ruainfer.engines.kernels.sm90_hopper.worker_extension.HopperQwen38WorkerExtension"
)
_BLACKWELL_KERNELS_CLS = (
    "ruainfer.engines.kernels.sm103_blackwell.deploy_kernels.Qwen3_5DeployKernels"
)
_BLACKWELL_WORKER_EXT = (
    "ruainfer.engines.kernels.sm103_blackwell.worker_extension.DeployWorkerExtension"
)
_GENERIC_WORKER_EXT = "ruainfer.engines.vllm.worker_hooks.VllmWorkerExtension"


def _arch_family(hardware: HardwareConfig | None) -> str:
    if hardware is None:
        return "auto"
    prof = hardware.profile.strip().lower()
    arch = str(hardware.extra.get("arch", "")).strip().lower()
    if prof in ("a800", "a100", "ampere", "sm80") or arch == "ampere":
        return "ampere"
    if prof in ("h100", "h800", "h200", "hopper", "sm90") or arch == "hopper":
        return "hopper"
    if prof in ("b300", "b200", "blackwell", "sm103", "sm103a") or arch == "blackwell":
        return "blackwell"
    if prof in ("rtx4090", "ada", "sm89") or arch == "ada":
        return "ada"
    return prof or "auto"


@register_engine("vllm")
class VllmEngineBackend(EngineBackend):
    """vLLM engine backend with per-architecture optimization presets."""

    name: ClassVar[str] = "vllm"
    supports_kv_eviction: ClassVar[bool] = True
    supports_speculative_decoding: ClassVar[bool] = True

    @classmethod
    def is_available(cls) -> bool:
        """Return whether ``vllm`` is importable in the active environment."""
        return importlib.util.find_spec("vllm") is not None

    def validate_config(
        self,
        model: ModelConfig,
        hardware: HardwareConfig | None = None,
    ) -> list[str]:
        """Validate ``ModelConfig`` against SM80/SM90/SM103a hardware constraints."""
        warnings: list[str] = []
        family = _arch_family(hardware)
        quant = (model.quantization.method or "").strip().lower()
        args = model.engine_args
        allow_unsafe = bool(args.get("allow_unsafe", False))

        if hardware is not None:
            if hardware.max_gpus == 1 and (
                len(model.gpus) > 1 or model.tensor_parallel_size > 1
            ):
                raise ConfigError(
                    f"hardware profile {hardware.profile!r} is strictly single-GPU "
                    f"(max_gpus=1), got gpus={model.gpus}, tp={model.tensor_parallel_size}"
                )
            if model.gpus and hardware.gpu_ids:
                disallowed = sorted(set(model.gpus) - set(hardware.gpu_ids))
                if disallowed:
                    warnings.append(
                        f"role {model.role.value} requests GPUs {disallowed} "
                        f"outside hardware.gpu_ids={hardware.gpu_ids}"
                    )

        if family == "ampere":
            if quant in ("fp8", "nvfp4", "modelopt_mixed") and not allow_unsafe:
                raise ConfigError(
                    f"A800/Ampere (SM80) does not support hardware {quant!r} quantization"
                )
            if args.get("enable_megakernel") and not allow_unsafe:
                raise ConfigError("SM103a megakernel cannot run on Ampere SM80")
            if args.get("enable_hopper_worker_ext") and not allow_unsafe:
                raise ConfigError("SM90a Hopper extension cannot run on Ampere SM80")
            if args.get("compile_mm_encoder"):
                warnings.append(
                    "compile_mm_encoder=True has known SM80 regression on Molmo2/Qwen"
                )
            if (
                hardware is not None
                and hardware.mps.enabled
                and model.tensor_parallel_size > 1
            ):
                warnings.append(
                    "CUDA MPS is discouraged for multi-GPU TP>1 workloads on A800"
                )

        elif family == "hopper":
            if quant in ("nvfp4", "modelopt_mixed") and not allow_unsafe:
                raise ConfigError(
                    f"Hopper (SM90) does not support Blackwell {quant!r} quantization"
                )
            if args.get("enable_megakernel") and not allow_unsafe:
                raise ConfigError("SM103a megakernel cannot run on Hopper SM90")

        elif family == "blackwell":
            if args.get("enable_hopper_worker_ext") and not allow_unsafe:
                raise ConfigError("SM90a Hopper extension cannot run on Blackwell")

        return warnings

    def _should_enable_megakernel(
        self,
        model: ModelConfig,
        hardware: HardwareConfig | None,
    ) -> bool:
        if model.role not in (ModelRole.PLANNER, ModelRole.OBSERVER):
            return False
        if _arch_family(hardware) != "blackwell":
            return False
        if not model.engine_args.get("enable_megakernel", False):
            return False
        if model.engine_args.get("enforce_eager", False):
            return False
        if model.tensor_parallel_size != 1 or model.max_num_seqs != 1:
            return False
        spec_method = (model.speculative.method or "").strip().lower()
        return model.speculative.enabled and spec_method in ("dflash2", "dflash")

    def build_launch_spec(
        self,
        model: ModelConfig,
        hardware: HardwareConfig | None = None,
        *,
        python_executable: str | None = None,
        config_path: str | Path | None = None,
    ) -> EngineLaunchSpec:
        """Build a vLLM ``EngineLaunchSpec`` for OpenAI HTTP or Role-RPC roles."""
        warnings = self.validate_config(model, hardware)
        py_bin = python_executable or sys.executable
        family = _arch_family(hardware)
        args = model.engine_args

        use_megakernel = self._should_enable_megakernel(model, hardware)
        use_hopper_ext = bool(
            family == "hopper"
            and model.role in (ModelRole.PLANNER, ModelRole.OBSERVER)
            and args.get("enable_hopper_worker_ext", False)
        )

        env: dict[str, str] = {}
        if model.gpus:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in model.gpus)
        _apply_mps_env(env, model, hardware)
        env = apply_worker_isolation_env(model, env, use_megakernel=use_megakernel)

        if use_megakernel:
            env["RUAINFER_BLACKWELL_KERNELS"] = _BLACKWELL_KERNELS_CLS
        if use_hopper_ext:
            env["VLLM_H100_FUSED_GDN_MTP"] = (
                "1" if args.get("enable_fused_gdn_mtp", True) else "0"
            )
            env["VLLM_H100_GDN_SPLITV"] = (
                "1" if args.get("enable_gdn_splitv", False) else "0"
            )
            env["VLLM_H100_CACHE_GEMMA_NORM"] = (
                "1" if args.get("enable_cache_gemma_norm", True) else "0"
            )
            env["VLLM_H100_BF16_GEMMA_NORM_FUSION"] = (
                "1" if args.get("enable_bf16_gemma_norm_fusion", False) else "0"
            )
            env["VLLM_H100_FUSED_QK_MROPE_GATE"] = (
                "1" if args.get("enable_fused_qk_mrope_gate", False) else "0"
            )
            env["VLLM_H100_FUSED_MTP_PRE_FC"] = (
                "1" if args.get("enable_fused_mtp_pre_fc", False) else "0"
            )

        if model.role in (ModelRole.PLANNER, ModelRole.OBSERVER):
            cmd = self._build_openai_server_cmd(
                py_bin,
                model,
                hardware,
                use_megakernel=use_megakernel,
                use_hopper_ext=use_hopper_ext,
            )
        else:
            cmd = self._build_role_rpc_cmd(
                py_bin, model, hardware, config_path=config_path
            )

        return EngineLaunchSpec(
            engine=self.name,
            role=model.role,
            model_id=model.model_id,
            command=cmd,
            env=env,
            host=model.host,
            port=model.port,
            unix_socket=model.unix_socket,
            supports_kv_eviction=self.supports_kv_eviction,
            capabilities=list(model.capabilities),
            warnings=warnings,
            metadata={
                "arch_family": family,
                "use_megakernel": use_megakernel,
                "use_hopper_ext": use_hopper_ext,
                "tensor_parallel_size": model.tensor_parallel_size,
                "data_parallel_size": model.data_parallel_size,
                "runner": args.get("runner"),
            },
        )

    def _build_openai_server_cmd(
        self,
        py_bin: str,
        model: ModelConfig,
        hardware: HardwareConfig | None,
        *,
        use_megakernel: bool,
        use_hopper_ext: bool,
    ) -> list[str]:
        args = model.engine_args
        cmd: list[str] = [
            py_bin,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            model.model_id,
            "--host",
            model.host,
            "--port",
            str(model.port),
            "--tensor-parallel-size",
            str(model.tensor_parallel_size),
            "--dtype",
            model.dtype,
            "--kv-cache-dtype",
            model.quantization.kv_cache_dtype,
            "--gpu-memory-utilization",
            str(model.gpu_memory_utilization),
            "--max-num-seqs",
            str(model.max_num_seqs),
        ]

        if model.max_model_len is not None:
            cmd.extend(["--max-model-len", str(model.max_model_len)])
        if model.max_num_batched_tokens is not None:
            cmd.extend(["--max-num-batched-tokens", str(model.max_num_batched_tokens)])

        if model.quantization.method:
            cmd.extend(["--quantization", model.quantization.method])
        if model.quantization.ssm_cache_dtype:
            cmd.extend(["--mamba-ssm-cache-dtype", model.quantization.ssm_cache_dtype])
        if args.get("mamba_cache_mode"):
            cmd.extend(["--mamba-cache-mode", str(args["mamba_cache_mode"])])
        if args.get("attention_backend"):
            cmd.extend(["--attention-backend", str(args["attention_backend"])])

        if model.enable_prefix_caching:
            cmd.append("--enable-prefix-caching")
        if args.get("prefix_caching_hash_algo"):
            cmd.extend(
                ["--prefix-caching-hash-algo", str(args["prefix_caching_hash_algo"])]
            )
        if args.get("mm_processor_cache_type"):
            cmd.extend(
                ["--mm-processor-cache-type", str(args["mm_processor_cache_type"])]
            )
        if args.get("mm_encoder_tp_mode"):
            cmd.extend(["--mm-encoder-tp-mode", str(args["mm_encoder_tp_mode"])])
        if args.get("allowed_local_media_path"):
            cmd.extend(
                [
                    "--allowed-local-media-path",
                    str(args["allowed_local_media_path"]),
                ]
            )

        if args.get("tool_call_parser"):
            cmd.extend(
                [
                    "--enable-auto-tool-choice",
                    "--tool-call-parser",
                    str(args["tool_call_parser"]),
                ]
            )
        if args.get("reasoning_parser"):
            cmd.extend(["--reasoning-parser", str(args["reasoning_parser"])])
        if args.get("async_scheduling", True) and not args.get("enforce_eager", False):
            cmd.append("--async-scheduling")
        if args.get("local_argmax_reduction"):
            cmd.append("--local-argmax-reduction")
        if args.get("fuse_fp8_quant"):
            cmd.append("--fuse-fp8-quant")

        if use_megakernel:
            cmd.extend(["--worker-extension-cls", _BLACKWELL_WORKER_EXT])
        elif use_hopper_ext:
            cmd.extend(["--worker-extension-cls", _HOPPER_WORKER_EXT])
        elif args.get("worker_extension_cls"):
            cmd.extend(["--worker-extension-cls", str(args["worker_extension_cls"])])

        spec_cfg = build_speculative_config(model)
        if spec_cfg is not None:
            cmd.extend(["--speculative-config", json.dumps(spec_cfg)])

        if args.get("enforce_eager", False) or not model.enable_cuda_graph:
            cmd.append("--enforce-eager")
        else:
            comp_cfg = build_compilation_config(model, hardware)
            cmd.extend(["--compilation-config", json.dumps(comp_cfg)])

        return cmd

    def _build_role_rpc_cmd(
        self,
        py_bin: str,
        model: ModelConfig,
        hardware: HardwareConfig | None,
        *,
        config_path: str | Path | None = None,
    ) -> list[str]:
        del hardware
        return build_role_worker_command(py_bin, model, config_path=config_path)
