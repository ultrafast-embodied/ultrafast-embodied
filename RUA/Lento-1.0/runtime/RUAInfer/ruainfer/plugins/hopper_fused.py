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

"""Opt-in Hopper SM90 fused CUDA kernel plugin for vLLM endpoints."""

from __future__ import annotations

from typing import ClassVar

from ruainfer.config.plan_models import EndpointLaunchSpec, PluginHookRecord
from ruainfer.config.schema import EndpointConfig, PluginConfig
from ruainfer.plugins.base import EndpointPlugin, PluginPreflightError, RuntimeProbe

HOPPER_WORKER_EXT = (
    "ruainfer.engines.kernels.sm90_hopper.worker_extension.HopperQwen38WorkerExtension"
)
HOPPER_REQUIRED_MODULES: tuple[str, ...] = (
    "vllm",
    "torch",
    "ruainfer.engines.kernels.sm90_hopper.worker_extension",
)
SUPPORTED_SM_CAPABILITIES: tuple[tuple[int, int], ...] = ((9, 0),)

_ENV_FLAG_SPEC: tuple[tuple[str, str, bool], ...] = (
    ("VLLM_H100_FUSED_GDN_MTP", "fused_gdn_mtp", True),
    ("VLLM_H100_GDN_SPLITV", "gdn_splitv", False),
    ("VLLM_H100_CACHE_GEMMA_NORM", "cache_gemma_norm", True),
    ("VLLM_H100_BF16_GEMMA_NORM_FUSION", "bf16_gemma_norm_fusion", False),
    ("VLLM_H100_FUSED_QK_MROPE_GATE", "fused_qk_mrope_gate", False),
    ("VLLM_H100_FUSED_MTP_PRE_FC", "fused_mtp_pre_fc", False),
    ("VLLM_H100_FUSED_DFLASH2_CONV", "fused_dflash2_conv", False),
)


class HopperFusedPlugin(EndpointPlugin):
    """Injects Hopper SM90 worker extension and kernel fusion environment flags."""

    name: ClassVar[str] = "hopper_fused"
    description: ClassVar[str] = (
        "Hopper SM90 fused GDN/MTP, GemmaRMSNorm, and QK-MRoPE-Gate worker "
        "extension hooks for vLLM endpoints."
    )

    def supports_endpoint(self, endpoint: EndpointConfig) -> bool:
        """Return whether ``endpoint`` targets a vLLM OpenAI server."""
        return endpoint.backend == "vllm"

    @staticmethod
    def _validate_endpoint_config(endpoint: EndpointConfig) -> None:
        errors: list[str] = []
        if endpoint.backend != "vllm":
            errors.append(f"requires backend='vllm', got backend={endpoint.backend!r}")
        existing_ext = endpoint.args.get("worker_extension_cls")
        if existing_ext and str(existing_ext) != HOPPER_WORKER_EXT:
            errors.append(
                f"conflicting args.worker_extension_cls={existing_ext!r}; "
                f"hopper_fused sets {HOPPER_WORKER_EXT!r}"
            )
        if errors:
            raise PluginPreflightError(
                "plugin 'hopper_fused' config preflight failed: " + "; ".join(errors)
            )

    def preflight_check(
        self,
        endpoint: EndpointConfig,
        plugin_config: PluginConfig | None = None,
        *,
        probe: RuntimeProbe | None = None,
    ) -> None:
        """Verify SM90 GPU capability and Hopper extension availability.

        Args:
            endpoint: Target endpoint configuration.
            plugin_config: Optional plugin options.
            probe: Optional runtime probe for dependency/GPU inspection.

        Raises:
            PluginPreflightError: If config or runtime prerequisites fail.
        """
        del plugin_config
        self._validate_endpoint_config(endpoint)
        active_probe = probe or RuntimeProbe()

        failures: list[str] = []
        if not active_probe.is_python_available(endpoint.python):
            failures.append(
                f"configured python interpreter not found: {endpoint.python!r}"
            )
        else:
            missing_mods = [
                mod
                for mod in HOPPER_REQUIRED_MODULES
                if not active_probe.is_module_available(mod, python_exe=endpoint.python)
            ]
            if missing_mods:
                failures.append("missing required modules: " + ", ".join(missing_mods))

        caps = active_probe.get_gpu_capabilities(
            endpoint.gpus or None,
            cuda_visible_devices=endpoint.env.get("CUDA_VISIBLE_DEVICES"),
        )
        if not caps:
            failures.append(
                "no CUDA GPU detected (requires Hopper SM90 compute capability 9.0)"
            )
        elif endpoint.gpus and len(caps) < len(endpoint.gpus):
            failures.append(
                f"requested GPUs {endpoint.gpus} not all visible/present "
                f"(resolved {len(caps)} GPU(s))"
            )
        else:
            unsupported = [
                f"{major}.{minor}"
                for major, minor in caps
                if (major, minor) not in SUPPORTED_SM_CAPABILITIES
            ]
            if unsupported:
                failures.append(
                    f"unsupported GPU compute capability {unsupported}; "
                    "hopper_fused requires SM90 (9.0)"
                )

        if failures:
            raise PluginPreflightError(
                "plugin 'hopper_fused' preflight failed: " + "; ".join(failures)
            )

    def apply(
        self,
        endpoint_spec: EndpointLaunchSpec,
        endpoint: EndpointConfig,
        plugin_config: PluginConfig | None = None,
    ) -> EndpointLaunchSpec:
        """Inject Hopper worker extension and SM90 fusion environment variables.

        Args:
            endpoint_spec: Endpoint launch specification to mutate.
            endpoint: Source endpoint configuration.
            plugin_config: Optional plugin options.

        Returns:
            Updated ``EndpointLaunchSpec``.

        Raises:
            PluginPreflightError: If config or worker extension conflicts occur.
        """
        self._validate_endpoint_config(endpoint)

        existing_flag = endpoint_spec.get_cli_option("--worker-extension-cls")
        if existing_flag and existing_flag != HOPPER_WORKER_EXT:
            raise PluginPreflightError(
                f"plugin 'hopper_fused' conflicts with existing "
                f"--worker-extension-cls={existing_flag!r}"
            )

        opts = plugin_config.options if plugin_config is not None else {}
        env_keys: list[str] = []
        for env_key, opt_key, default_val in _ENV_FLAG_SPEC:
            arg_key = f"enable_{opt_key}"
            raw_val = opts.get(opt_key, endpoint.args.get(arg_key, default_val))
            endpoint_spec.env[env_key] = "1" if bool(raw_val) else "0"
            env_keys.append(env_key)

        if "gdn_splitv_max_blocks" in opts:
            endpoint_spec.env["VLLM_H100_GDN_SPLITV_MAX_BLOCKS"] = str(
                int(opts["gdn_splitv_max_blocks"])
            )
            env_keys.append("VLLM_H100_GDN_SPLITV_MAX_BLOCKS")

        endpoint_spec.set_cli_option("--worker-extension-cls", HOPPER_WORKER_EXT)

        if self.name not in endpoint_spec.applied_plugins:
            endpoint_spec.applied_plugins.append(self.name)
        endpoint_spec.plugin_hooks.append(
            PluginHookRecord(
                plugin=self.name,
                env_keys=env_keys,
                cli_flags=["--worker-extension-cls"],
                worker_extension_cls=HOPPER_WORKER_EXT,
            )
        )
        return endpoint_spec
