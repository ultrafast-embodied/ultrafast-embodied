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

"""Opt-in Molmo2 lossless point-template n-gram speculative plugin."""

from __future__ import annotations

import json
from typing import Any, ClassVar

from ruainfer.config.plan_models import EndpointLaunchSpec, PluginHookRecord
from ruainfer.config.schema import EndpointConfig, PluginConfig
from ruainfer.plugins.base import EndpointPlugin, PluginPreflightError, RuntimeProbe


def _molmo_module_name() -> str:
    return ".".join(("ruainfer", "models", "molmo"))


def _molmo_worker_ext_cls() -> str:
    return ".".join(("ruainfer", "models", "molmo", "MolmoSpecWorkerExtension"))


class MolmoPointNgramPlugin(EndpointPlugin):
    """Configures vLLM V1 runner isolation and MolmoSpecWorkerExtension hooks."""

    name: ClassVar[str] = "molmo_point_ngram"
    description: ClassVar[str] = (
        "Lossless Molmo2 point-coordinate NgramProposer patch and V1 runner "
        "isolation for vLLM and vLLM-backed Molmo grounder endpoints."
    )

    def supports_endpoint(self, endpoint: EndpointConfig) -> bool:
        """Return whether ``endpoint`` can host Molmo2 point-ngram hooks."""
        if endpoint.backend == "vllm":
            return True
        if endpoint.backend == "role_worker":
            return (
                endpoint.adapter == "molmo" and (endpoint.runtime or "vllm") == "vllm"
            )
        return False

    @staticmethod
    def _validate_endpoint_config(endpoint: EndpointConfig) -> None:
        errors: list[str] = []
        if endpoint.backend == "sglang":
            errors.append("requires vLLM runtime, got backend='sglang'")
        elif endpoint.backend == "role_worker":
            if endpoint.adapter != "molmo":
                errors.append(
                    f"role_worker endpoint requires adapter='molmo', got {endpoint.adapter!r}"
                )
            runtime = endpoint.runtime or "vllm"
            if runtime != "vllm":
                errors.append(
                    f"role_worker endpoint requires runtime='vllm', got {runtime!r}"
                )

        spec = endpoint.speculative
        if spec is not None:
            if not spec.enabled:
                errors.append(
                    "requires speculative.enabled=True when speculative is set"
                )
            elif spec.method not in ("point_ngram", "ngram"):
                errors.append(
                    f"incompatible speculative.method={spec.method!r}; "
                    "expected 'point_ngram' or 'ngram'"
                )

        ext_cls = _molmo_worker_ext_cls()
        existing_ext = endpoint.args.get("worker_extension_cls")
        if existing_ext and str(existing_ext) != ext_cls:
            errors.append(
                f"conflicting args.worker_extension_cls={existing_ext!r}; "
                f"molmo_point_ngram sets {ext_cls!r}"
            )

        if errors:
            raise PluginPreflightError(
                "plugin 'molmo_point_ngram' config preflight failed: "
                + "; ".join(errors)
            )

    def preflight_check(
        self,
        endpoint: EndpointConfig,
        plugin_config: PluginConfig | None = None,
        *,
        probe: RuntimeProbe | None = None,
    ) -> None:
        """Verify vLLM/Molmo modules, GPU presence, and endpoint compatibility.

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
            required_mods = ("vllm", _molmo_module_name())
            missing_mods = [
                mod
                for mod in required_mods
                if not active_probe.is_module_available(mod, python_exe=endpoint.python)
            ]
            if missing_mods:
                failures.append("missing required modules: " + ", ".join(missing_mods))

        caps = active_probe.get_gpu_capabilities(
            endpoint.gpus or None,
            cuda_visible_devices=endpoint.env.get("CUDA_VISIBLE_DEVICES"),
        )
        if not caps:
            failures.append("no CUDA GPU detected for vLLM Molmo point_ngram serving")

        if failures:
            raise PluginPreflightError(
                "plugin 'molmo_point_ngram' preflight failed: " + "; ".join(failures)
            )

    def apply(
        self,
        endpoint_spec: EndpointLaunchSpec,
        endpoint: EndpointConfig,
        plugin_config: PluginConfig | None = None,
    ) -> EndpointLaunchSpec:
        """Apply Molmo point-ngram speculative config, V1 runner isolation, and worker ext.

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
        opts = plugin_config.options if plugin_config is not None else {}
        ext_cls = _molmo_worker_ext_cls()

        spec_cfg: dict[str, Any] = {
            "method": "ngram",
            "num_speculative_tokens": (
                endpoint.speculative.num_tokens
                if endpoint.speculative is not None
                else int(opts.get("num_tokens", 7))
            ),
            "prompt_lookup_max": (
                endpoint.speculative.prompt_lookup_max
                if endpoint.speculative is not None
                and endpoint.speculative.prompt_lookup_max is not None
                else int(opts.get("prompt_lookup_max", 3))
            ),
            "prompt_lookup_min": (
                endpoint.speculative.prompt_lookup_min
                if endpoint.speculative is not None
                and endpoint.speculative.prompt_lookup_min is not None
                else int(opts.get("prompt_lookup_min", 2))
            ),
        }

        endpoint_spec.env["VLLM_USE_V2_MODEL_RUNNER"] = "0"
        endpoint_spec.env["RUAINFER_MOLMO_POINT_NGRAM"] = "1"
        env_keys = ["VLLM_USE_V2_MODEL_RUNNER", "RUAINFER_MOLMO_POINT_NGRAM"]
        cli_flags: list[str] = []

        if endpoint.backend == "vllm":
            existing_flag = endpoint_spec.get_cli_option("--worker-extension-cls")
            if existing_flag and existing_flag != ext_cls:
                raise PluginPreflightError(
                    f"plugin 'molmo_point_ngram' conflicts with existing "
                    f"--worker-extension-cls={existing_flag!r}"
                )
            endpoint_spec.set_cli_option("--worker-extension-cls", ext_cls)
            cli_flags.append("--worker-extension-cls")
            if endpoint_spec.get_cli_option("--speculative-config") is None:
                endpoint_spec.set_cli_option(
                    "--speculative-config",
                    json.dumps(spec_cfg, sort_keys=True),
                )
                cli_flags.append("--speculative-config")
        else:
            endpoint_spec.env["RUAINFER_WORKER_EXTENSION_CLS"] = ext_cls
            env_keys.append("RUAINFER_WORKER_EXTENSION_CLS")
            endpoint_spec.metadata["molmo_point_ngram"] = {
                "worker_extension_cls": ext_cls,
                "speculative_config": spec_cfg,
            }

        if self.name not in endpoint_spec.applied_plugins:
            endpoint_spec.applied_plugins.append(self.name)
        endpoint_spec.plugin_hooks.append(
            PluginHookRecord(
                plugin=self.name,
                env_keys=env_keys,
                cli_flags=cli_flags,
                worker_extension_cls=ext_cls,
                notes=[f"speculative_config={spec_cfg}"],
            )
        )
        return endpoint_spec
