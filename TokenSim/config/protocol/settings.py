"""Af config."""

from __future__ import annotations

from dataclasses import InitVar
from typing import Any

from pydantic import ConfigDict, field_validator, model_validator
from pydantic.dataclasses import Field, dataclass

from TokenSim.config.protocol.jitter import AFJitterConfig
from TokenSim.config.protocol.transport_effects import AFTransportEffectsConfig

from TokenSim.config.protocol.common import (
    AF_LATENCY_FALLBACKS,
    AF_LATENCY_PROVIDERS,
    _AF_CONFIG_DTYPE_FIELDS,
    _NEW_DTYPE_FIELDS,
    _canonical_config_dtype,
    _capture_explicit_fields,
)
from TokenSim.config.protocol.communication import (
    AFCommunicationFabricConfig,
    AFCommunicationTimingConfig,
)
from TokenSim.config.protocol.domains import ExecutionDomainConfig
from TokenSim.config.protocol.links import AFEffectiveDTypes, AFLinkConfig
from TokenSim.errors import ConfigurationError
from TokenSim.hardware.domains import CommunicationDomainConfig


@dataclass(config=ConfigDict(extra="forbid"))
class AFConfig:
    enabled: bool = False
    af_block_size: int = 1
    links: list[AFLinkConfig] = Field(default_factory=list)
    communication_fabrics: list[AFCommunicationFabricConfig] = Field(
        default_factory=list
    )
    execution_domains: list[ExecutionDomainConfig] = Field(default_factory=list)
    trace_enabled: bool = True
    # ``injected``: the caller supplies compute/transfer providers (tests).
    # ``operator_table``: the engine prices AF stages from the device operator
    # tables in ``data/operator_data`` and AF transfers from the link classes
    # in ``data/topologies/links.yaml``.
    latency_provider: str = "injected"
    # Operator-data backend for AF devices (defaults to the run-wide choice).
    operator_backend: str | None = None
    # ``table_first`` | ``table_only`` | ``analytical_only`` (defaults to the
    # run-wide ``--latency_fallback``).
    latency_fallback: str | None = None
    router_location: str = "a"
    routed_expert_execution: str = "grouped"
    transport_router_logits: bool = False
    af_dtype: str | None = None
    weight_dtype: str | None = None
    activation_dtype: str | None = None
    kv_cache_dtype: str | None = None
    dtype_presence_input: InitVar[tuple[str, ...]] = ()
    communication_timing: AFCommunicationTimingConfig = Field(
        default_factory=AFCommunicationTimingConfig
    )
    transfer_topology_mode: str = "physical"
    communication_resource_scope: str = "fabric"
    endpoint_transfer_occupancy: str = "service"
    communication_domains: CommunicationDomainConfig | None = None
    service_estimate_cache: bool = True
    dag_template_cache: bool = True
    dag_template_cache_max_tokens: int = 0
    execution_protocol: str = "partial_return"
    compute_execution_mode: str = "eager"
    graph_submit_us: float = 4.0
    graph_device_kernel_us: float = 0.2
    coalesce_ready_transfers: bool = False
    ffn_batching: bool = True
    ffn_batch_wait_us: float = 5.0
    ffn_batch_max_tokens: int = 0
    max_inflight_blocks: int = 0
    peer_layer_barrier: bool = False
    jitter_model: AFJitterConfig = Field(default_factory=AFJitterConfig)
    transport_effects: AFTransportEffectsConfig = Field(
        default_factory=AFTransportEffectsConfig
    )
    operation_service_profile: dict[str, Any] | None = None
    transport_service_profile: dict[str, Any] | None = None
    engine_overhead_profile: dict[str, Any] | None = None
    calibration_environment: dict[str, str] = Field(default_factory=dict)
    routing_replay: dict[str, Any] | None = None
    max_inflight_scope: str = "iteration"

    @model_validator(mode="before")
    @classmethod
    def _capture_dtype_presence(cls, value: Any) -> Any:
        return _capture_explicit_fields(
            value,
            field_names=_AF_CONFIG_DTYPE_FIELDS,
            positional_names=(
                "enabled",
                "af_block_size",
                "links",
                "communication_fabrics",
                "execution_domains",
                "trace_enabled",
                "latency_provider",
                "operator_backend",
                "latency_fallback",
                "router_location",
                "routed_expert_execution",
                "transport_router_logits",
                "af_dtype",
                "weight_dtype",
                "activation_dtype",
                "kv_cache_dtype",
            ),
            init_var_name="dtype_presence_input",
        )

    @field_validator(
        "enabled",
        "trace_enabled",
        "service_estimate_cache",
        "dag_template_cache",
        "coalesce_ready_transfers",
        "ffn_batching",
        "peer_layer_barrier",
        mode="before",
    )
    @classmethod
    def _validate_boolean_type(cls, value: Any, info) -> bool:
        if type(value) is not bool:
            raise ConfigurationError(f"af.{info.field_name} must be a boolean")
        return value

    @field_validator(
        "af_block_size",
        "dag_template_cache_max_tokens",
        "ffn_batch_max_tokens",
        "max_inflight_blocks",
        mode="before",
    )
    @classmethod
    def _validate_block_size_type(cls, value: Any, info) -> int:
        if type(value) is not int:
            raise ConfigurationError(f"{info.field_name} must be an integer")
        return value

    @field_validator(
        "graph_submit_us", "graph_device_kernel_us", "ffn_batch_wait_us", mode="before"
    )
    @classmethod
    def _validate_graph_cost(cls, value: Any, info):
        from TokenSim.config.validation import number

        number(value, info.field_name)
        return value

    def __post_init__(self, dtype_presence_input: tuple[str, ...]) -> None:
        if self.endpoint_transfer_occupancy not in {"service", "wire"}:
            raise ConfigurationError(
                "AF endpoint transfer occupancy must be service or wire"
            )
        if (
            self.endpoint_transfer_occupancy == "wire"
            and self.communication_resource_scope != "endpoint"
        ):
            raise ConfigurationError(
                "wire occupancy requires endpoint communication resources"
            )
        from TokenSim.config.validation import integer

        integer(self.dag_template_cache_max_tokens, "AF DAG cache token limit")
        integer(self.ffn_batch_max_tokens, "AF F batch token limit")
        integer(self.max_inflight_blocks, "AF in-flight block limit")
        if self.max_inflight_scope not in {"iteration", "owner"}:
            raise ConfigurationError("AF in-flight scope must be iteration or owner")
        self._explicit_dtype_fields = frozenset(dtype_presence_input)
        if self.transfer_topology_mode not in {"physical", "flat_link"}:
            raise ConfigurationError(
                "af.transfer_topology_mode must be physical or flat_link"
            )
        if self.communication_resource_scope not in {"fabric", "endpoint"}:
            raise ConfigurationError(
                "communication_resource_scope must be fabric or endpoint"
            )
        if (
            self.communication_resource_scope == "endpoint"
            and self.transfer_topology_mode != "flat_link"
        ):
            raise ConfigurationError(
                "endpoint injection uses flat_link services; physical mode has node-domain budgets"
            )
        self.dtype_presence_input = tuple(sorted(self._explicit_dtype_fields))
        if type(self.enabled) is not bool:
            raise ConfigurationError("af.enabled must be a boolean")
        if type(self.trace_enabled) is not bool:
            raise ConfigurationError("af.trace_enabled must be a boolean")
        if self.execution_protocol not in {"partial_return", "vllm_afd"}:
            raise ConfigurationError(
                "af.execution_protocol must be partial_return or vllm_afd"
            )
        from TokenSim.config.validation import number

        if self.compute_execution_mode not in {"eager", "cuda_graph"}:
            raise ConfigurationError(
                "compute_execution_mode must be eager or cuda_graph"
            )
        number(self.graph_submit_us, "graph submit cost")
        number(self.graph_device_kernel_us, "graph device kernel cost")
        timing = self.communication_timing
        if timing.native_call_order_enabled and not timing.native_control_enabled:
            raise ConfigurationError(
                "native call order requires native_control_enabled=true"
            )
        if (
            self.engine_overhead_profile is not None
            or self.routing_replay is not None
            or self.operation_service_profile is not None
            or self.transport_service_profile is not None
        ):
            if (
                self.execution_protocol != "vllm_afd"
                or not timing.enabled
                or not timing.native_control_enabled
            ):
                raise ConfigurationError(
                    "native profile/replay requires vllm_afd with separated timing and native control"
                )
        control_costs = (
            timing.control_encode_us,
            timing.control_h2d_us,
            timing.control_length_readback_us,
            timing.control_payload_readback_us,
            timing.control_decode_us,
        )
        if any(control_costs) and not timing.native_control_enabled:
            raise ConfigurationError(
                "control costs require native_control_enabled=true"
            )
        if any(
            (
                timing.a_step_prepare_us,
                timing.f_step_prepare_us,
                timing.host_receive_submit_us,
                timing.native_control_enabled,
            )
        ) and (not timing.enabled or self.execution_protocol != "vllm_afd"):
            raise ConfigurationError(
                "fixed host preparation requires vllm_afd and separated timing"
            )
        if timing.compute_submit_us and not timing.enabled:
            raise ConfigurationError("compute_submit_us requires separated timing")
        if self.execution_protocol == "vllm_afd":
            # The measured Qwen3 plugin owns gate, experts and combine on F.
            # Router placement is a protocol property, not a sweep parameter.
            self.router_location = "f"
            if self.transport_router_logits:
                raise ConfigurationError(
                    "vllm_afd does not transport A-side router logits"
                )
            if self.routed_expert_execution != "grouped":
                raise ConfigurationError("vllm_afd requires grouped expert execution")
            if not self.communication_timing.enabled:
                raise ConfigurationError(
                    "vllm_afd requires communication_timing.enabled=true"
                )
        if self.af_block_size < 1:
            raise ConfigurationError("af_block_size must be a positive integer")
        if (
            self.execution_protocol == "partial_return"
            and self.ffn_batching
            and 0 < self.ffn_batch_max_tokens < self.af_block_size
        ):
            raise ConfigurationError(
                "ffn_batch_max_tokens must fit one af_block_size microbatch"
            )
        if self.latency_provider not in AF_LATENCY_PROVIDERS:
            raise ConfigurationError(
                "af.latency_provider must be one of " + ", ".join(AF_LATENCY_PROVIDERS)
            )
        if self.operator_backend is not None and (
            not isinstance(self.operator_backend, str)
            or not self.operator_backend.strip()
        ):
            raise ConfigurationError("af.operator_backend must be a non-empty string")
        if (
            self.latency_fallback is not None
            and self.latency_fallback not in AF_LATENCY_FALLBACKS
        ):
            raise ConfigurationError(
                "af.latency_fallback must be one of " + ", ".join(AF_LATENCY_FALLBACKS)
            )
        if self.router_location not in {"a", "f"}:
            raise ConfigurationError("af.router_location must be 'a' or 'f'")
        if self.routed_expert_execution not in {"grouped", "per_expert"}:
            raise ConfigurationError(
                "af.routed_expert_execution must be 'grouped' or 'per_expert'"
            )
        if type(self.transport_router_logits) is not bool:
            raise ConfigurationError("af.transport_router_logits must be a boolean")
        for field_name in self._explicit_dtype_fields:
            setattr(
                self,
                field_name,
                _canonical_config_dtype(getattr(self, field_name), field_name),
            )
        self.validate_dtype_style()

    @property
    def explicit_dtype_fields(self) -> frozenset[str]:
        return self._explicit_dtype_fields

    def validate_dtype_style(self) -> None:
        explicit_new = set(self._explicit_dtype_fields).intersection(_NEW_DTYPE_FIELDS)
        for link in self.links:
            explicit_new.update(link.explicit_dtype_fields)
        if "af_dtype" in self._explicit_dtype_fields and explicit_new:
            raise ConfigurationError(
                "legacy af_dtype cannot be combined with explicit dtype role fields; "
                f"remove af_dtype or {sorted(explicit_new)}"
            )

    def resolve_dtypes(
        self,
        *,
        model_dtype: str,
        link: AFLinkConfig | None = None,
        model_kv_cache_dtype: str | None = None,
    ) -> AFEffectiveDTypes:
        self.validate_dtype_style()
        model_value = _canonical_config_dtype(model_dtype, "activation_dtype")
        if "af_dtype" in self._explicit_dtype_fields:
            legacy = self.af_dtype
            return AFEffectiveDTypes(
                weight_dtype=legacy,
                activation_dtype=legacy,
                kv_cache_dtype=legacy,
                a_to_f_dtype=legacy,
                f_to_a_dtype=legacy,
                sources=tuple(
                    (role, "legacy:af_dtype") for role in sorted(_NEW_DTYPE_FIELDS)
                ),
                legacy_mapped=True,
                deprecated_fields=("af_dtype",),
            )

        weight = self.weight_dtype or model_value
        activation = self.activation_dtype or model_value
        if self.kv_cache_dtype is not None:
            kv_cache = self.kv_cache_dtype
            kv_source = "af.kv_cache_dtype"
        elif model_kv_cache_dtype is not None:
            kv_cache = _canonical_config_dtype(model_kv_cache_dtype, "kv_cache_dtype")
            kv_source = "model.kv_cache_dtype"
        else:
            kv_cache = activation
            kv_source = "af.activation_dtype"
        a_to_f = (
            link.a_to_f_dtype
            if link is not None and link.a_to_f_dtype is not None
            else activation
        )
        f_to_a = (
            link.f_to_a_dtype
            if link is not None and link.f_to_a_dtype is not None
            else activation
        )
        sources = {
            "weight_dtype": (
                "af.weight_dtype"
                if "weight_dtype" in self._explicit_dtype_fields
                else "model.dtype"
            ),
            "activation_dtype": (
                "af.activation_dtype"
                if "activation_dtype" in self._explicit_dtype_fields
                else "model.dtype"
            ),
            "kv_cache_dtype": kv_source,
            "a_to_f_dtype": (
                "af.link.a_to_f_dtype"
                if link is not None and "a_to_f_dtype" in link.explicit_dtype_fields
                else "af.activation_dtype"
            ),
            "f_to_a_dtype": (
                "af.link.f_to_a_dtype"
                if link is not None and "f_to_a_dtype" in link.explicit_dtype_fields
                else "af.activation_dtype"
            ),
        }
        return AFEffectiveDTypes(
            weight_dtype=weight,
            activation_dtype=activation,
            kv_cache_dtype=kv_cache,
            a_to_f_dtype=a_to_f,
            f_to_a_dtype=f_to_a,
            sources=tuple(sorted(sources.items())),
        )
