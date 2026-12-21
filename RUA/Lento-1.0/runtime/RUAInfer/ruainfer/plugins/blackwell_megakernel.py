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

"""Opt-in Blackwell SM100/SM103 megakernel plugin for vLLM endpoints."""

from __future__ import annotations

from typing import Any, ClassVar

from ruainfer.config.plan_models import EndpointLaunchSpec, PluginHookRecord
from ruainfer.config.schema import EndpointConfig, PluginConfig
from ruainfer.plugins.base import EndpointPlugin, PluginPreflightError, RuntimeProbe

BLACKWELL_KERNELS_CLS = (
    "ruainfer.engines.kernels.sm103_blackwell.deploy_kernels.Qwen3_5DeployKernels"
)
BLACKWELL_WORKER_EXT = (
    "ruainfer.engines.kernels.sm103_blackwell.worker_extension.DeployWorkerExtension"
)
BLACKWELL_REQUIRED_MODULES: tuple[str, ...] = (
    "vllm",
    "torch",
    "ruainfer.engines.kernels.sm103_blackwell.worker_extension",
    "ruainfer.engines.kernels.sm103_blackwell.deploy_kernels",
)
SUPPORTED_SM_CAPABILITIES: tuple[tuple[int, int], ...] = ((10, 0), (10, 3))

# Override HuggingFace checkpoint defaults (e.g. top_k=20) so direct OpenAI
# requests hit SM103a SpecSampler without needing an HTTP normalizing proxy.
SPECSAMPLER_GENERATION_OVERRIDES: dict[str, Any] = {
    "top_k": 0,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "repetition_penalty": 1.0,
}


class BlackwellMegakernelPlugin(EndpointPlugin):
    """Injects Blackwell SM100/SM103 megakernel worker hooks and SpecSampler overrides."""

    name: ClassVar[str] = "blackwell_megakernel"
    description: ClassVar[str] = (
        "Blackwell SM100/SM103 persistent decode megakernels and SpecSampler "
        "generation_config normalization for single-session vLLM DFlash2 endpoints."
    )

    def supports_endpoint(self, endpoint: EndpointConfig) -> bool:
        """Return whether ``endpoint`` targets a vLLM OpenAI server."""
        return endpoint.backend == "vllm"

    @staticmethod
    def _validate_endpoint_config(
        endpoint: EndpointConfig,
        plugin_config: PluginConfig | None = None,
    ) -> None:
        del plugin_config
        errors: list[str] = []
        if endpoint.backend != "vllm":
            errors.append(f"requires backend='vllm', got backend={endpoint.backend!r}")
        if endpoint.enforce_eager or not endpoint.enable_cuda_graph:
            errors.append(
                "requires CUDA graphs enabled "
                "(enable_cuda_graph=True, enforce_eager=False)"
            )
        if endpoint.tp != 1:
            errors.append(f"requires tp=1, got tp={endpoint.tp}")
        if endpoint.max_num_seqs != 1:
            errors.append(
                "requires max_num_seqs=1 for single-session megakernel decode, "
                f"got max_num_seqs={endpoint.max_num_seqs!r}"
            )
        spec = endpoint.speculative
        if spec is None or not spec.enabled or spec.method not in ("dflash2", "dflash"):
            method = spec.method if spec is not None else None
            errors.append(
                f"requires speculative.method in ('dflash2', 'dflash'), got {method!r}"
            )
        else:
            if spec.num_tokens != 7:
                errors.append(
                    f"requires speculative.num_tokens=7, got {spec.num_tokens}"
                )
            if spec.draft_sample_method not in (None, "probabilistic"):
                errors.append(
                    "requires speculative.draft_sample_method='probabilistic', "
                    f"got {spec.draft_sample_method!r}"
                )

        existing_ext = endpoint.args.get("worker_extension_cls")
        if existing_ext and str(existing_ext) != BLACKWELL_WORKER_EXT:
            errors.append(
                f"conflicting args.worker_extension_cls={existing_ext!r}; "
                f"blackwell_megakernel sets {BLACKWELL_WORKER_EXT!r}"
            )

        if errors:
            detail = "; ".join(errors)
            raise PluginPreflightError(
                f"plugin 'blackwell_megakernel' config preflight failed: {detail}"
            )

    def preflight_check(
        self,
        endpoint: EndpointConfig,
        plugin_config: PluginConfig | None = None,
        *,
        probe: RuntimeProbe | None = None,
    ) -> None:
        """Verify SM100/SM103 GPU capability, vLLM/kernel modules, and endpoint config.

        Args:
            endpoint: Target endpoint configuration.
            plugin_config: Optional plugin options.
            probe: Optional runtime probe for dependency/GPU inspection.

        Raises:
            PluginPreflightError: If config or runtime prerequisites fail.
        """
        self._validate_endpoint_config(endpoint, plugin_config)
        active_probe = probe or RuntimeProbe()

        failures: list[str] = []
        if not active_probe.is_python_available(endpoint.python):
            failures.append(
                f"configured python interpreter not found: {endpoint.python!r}"
            )
        else:
            missing_mods = [
                mod
                for mod in BLACKWELL_REQUIRED_MODULES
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
                "no CUDA GPU detected (requires Blackwell SM100/SM103 compute capability 10.0 or 10.3)"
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
                    "blackwell_megakernel strictly requires SM100 (10.0) or SM103 (10.3)"
                )

        if failures:
            raise PluginPreflightError(
                "plugin 'blackwell_megakernel' preflight failed: " + "; ".join(failures)
            )

    def apply(
        self,
        endpoint_spec: EndpointLaunchSpec,
        endpoint: EndpointConfig,
        plugin_config: PluginConfig | None = None,
    ) -> EndpointLaunchSpec:
        """Inject Blackwell worker extension, SpecSampler generation overrides, and env vars.

        Args:
            endpoint_spec: Endpoint launch specification to mutate.
            endpoint: Source endpoint configuration.
            plugin_config: Optional plugin options.

        Returns:
            Updated ``EndpointLaunchSpec``.

        Raises:
            PluginPreflightError: If config constraints or worker extension conflict.
        """
        self._validate_endpoint_config(endpoint, plugin_config)

        existing_flag = endpoint_spec.get_cli_option("--worker-extension-cls")
        if existing_flag and existing_flag != BLACKWELL_WORKER_EXT:
            raise PluginPreflightError(
                f"plugin 'blackwell_megakernel' conflicts with existing "
                f"--worker-extension-cls={existing_flag!r}"
            )

        endpoint_spec.env["RUAINFER_BLACKWELL_KERNELS"] = BLACKWELL_KERNELS_CLS
        endpoint_spec.env["VLLM_USE_V2_MODEL_RUNNER"] = "1"
        endpoint_spec.env["VLLM_DISABLE_COMPILE_CACHE"] = "1"

        endpoint_spec.set_cli_option("--worker-extension-cls", BLACKWELL_WORKER_EXT)
        merged_gen_cfg = endpoint_spec.merge_json_cli_option(
            "--override-generation-config",
            SPECSAMPLER_GENERATION_OVERRIDES,
            prefer_updates=True,
        )

        if self.name not in endpoint_spec.applied_plugins:
            endpoint_spec.applied_plugins.append(self.name)
        endpoint_spec.plugin_hooks.append(
            PluginHookRecord(
                plugin=self.name,
                env_keys=[
                    "RUAINFER_BLACKWELL_KERNELS",
                    "VLLM_USE_V2_MODEL_RUNNER",
                    "VLLM_DISABLE_COMPILE_CACHE",
                ],
                cli_flags=[
                    "--worker-extension-cls",
                    "--override-generation-config",
                ],
                worker_extension_cls=BLACKWELL_WORKER_EXT,
                notes=[
                    f"override_generation_config={merged_gen_cfg}",
                ],
            )
        )
        return endpoint_spec
