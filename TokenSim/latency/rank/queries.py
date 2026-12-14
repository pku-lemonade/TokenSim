from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Literal, Mapping, Protocol, get_args

from TokenSim.deployment.planning.batching import ForwardPhase
from TokenSim.moe.routing_models import RoutingAssignment


# Order used to combine estimates from several operators or measured shapes.
MatchType = Literal["exact", "interpolated", "clamped", "extrapolated", "analytical"]
MATCH_TYPES = get_args(MatchType)


LayerType = Literal["dense", "moe"]
ComputeStage = Literal[
    "a",
    "router",
    "expert",
    "attention",
    "dense_ffn",
    "routed_expert",
    "shared_expert",
    "weighted_combine",
    "residual",
    "encode",
    "decode",
    "layout",
]
TensorLayout = Literal["sharded", "replicated", "partial"]
CommunicationKind = Literal["endpoint_leg", "collective"]

RoutingEdge = RoutingAssignment


@dataclass(frozen=True)
class RankEndpoint:
    domain: str
    domain_rank: int
    physical_worker: str
    device_type: str
    dp_rank: int = 0
    tp_rank: int = 0
    ep_rank: int = 0

    def __post_init__(self) -> None:
        if not self.domain:
            raise ValueError("AF endpoint domain must be non-empty")
        if not self.physical_worker:
            raise ValueError("AF endpoint physical_worker must be non-empty")
        if not self.device_type:
            raise ValueError("AF endpoint device_type must be non-empty")
        for name in ("domain_rank", "dp_rank", "tp_rank", "ep_rank"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"AF endpoint {name} must be a non-negative integer")


@dataclass(frozen=True)
class TensorSlice:
    tensor_item_id: str
    interval: tuple[int, int]
    layout: TensorLayout
    owner_domain: str | None = None
    owner_domain_rank: int | None = None
    owner_dp_rank: int | None = None
    owner_tp_rank: int | None = None
    owner_physical_worker: str | None = None
    partial_id: str | None = None
    canonical_producer: str | None = None
    routing_weight: float | None = None
    element_count: int | None = None
    payload_bytes: int | None = None

    def __post_init__(self) -> None:
        if not self.tensor_item_id:
            raise ValueError("AF tensor slice tensor_item_id must be non-empty")
        if (
            not isinstance(self.interval, tuple)
            or len(self.interval) != 2
            or any(type(value) is not int for value in self.interval)
            or self.interval[0] < 0
            or self.interval[1] <= self.interval[0]
        ):
            raise ValueError(
                "AF tensor slice interval must be a non-empty half-open integer range"
            )
        if self.layout not in {"sharded", "replicated", "partial"}:
            raise ValueError(f"unsupported AF tensor layout {self.layout!r}")
        for name in ("owner_domain_rank", "owner_dp_rank", "owner_tp_rank"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(
                    f"AF tensor slice {name} must be a non-negative integer"
                )
        for name in ("element_count", "payload_bytes"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(
                    f"AF tensor slice {name} must be a non-negative integer"
                )
        if self.routing_weight is not None and (
            isinstance(self.routing_weight, bool)
            or not isinstance(self.routing_weight, (int, float))
            or not math.isfinite(self.routing_weight)
            or self.routing_weight < 0
        ):
            raise ValueError(
                "AF tensor slice routing_weight must be finite and non-negative"
            )


@dataclass(frozen=True)
class ComputeQuery:
    iteration_id: int
    block_id: int
    layer_id: int
    phase: ForwardPhase
    stage: ComputeStage
    token_count: int
    context_lengths: tuple[int, ...]
    model_id: str
    dtype: str
    device_type: str
    worker_id: int
    operation: str = ""
    source_domain: str | None = None
    dp_rank: int = 0
    tp_rank: int = 0
    ep_rank: int = 0
    logical_participant: str | None = None
    physical_worker: str | None = None
    local_shape: Mapping[str, int] = field(default_factory=dict)
    local_token_count: int | None = None
    expert_ids: tuple[int, ...] = ()
    expert_workload: tuple[tuple[int, int], ...] = ()
    tp_group: tuple[int, ...] = ()
    ep_group: tuple[int, ...] = ()
    layer_type: LayerType | None = None
    original_token_count: int | None = None
    assignment_count: int | None = None
    input_edge_count: int | None = None
    output_token_count: int | None = None
    weight_dtype: str | None = None
    activation_dtype: str | None = None
    kv_cache_dtype: str | None = None
    a_to_f_dtype: str | None = None
    f_to_a_dtype: str | None = None
    logical_stage_id: str | None = None
    tensor_slices: tuple[TensorSlice, ...] = ()
    owner_endpoint: RankEndpoint | None = None
    routing_edges: tuple[RoutingEdge, ...] = ()
    source_dtype: str | None = None
    target_dtype: str | None = None
    query_lengths: tuple[int, ...] = ()
    source_layout: TensorLayout | None = None
    target_layout: TensorLayout | None = None


@dataclass(frozen=True)
class TransferQuery:
    iteration_id: int
    block_id: int
    layer_id: int
    phase: ForwardPhase
    direction: str
    token_count: int
    hidden_size: int
    dtype: str
    source_device: str
    target_device: str
    network: str
    operation: str = "af_a_to_f"
    link_group: str | None = None
    group_size: int | None = None
    payload_bytes: int | None = None
    top_k: int = 1
    source_domain: str | None = None
    target_domain: str | None = None
    logical_participants: tuple[str, ...] = ()
    participant_ranks: tuple[int, ...] = ()
    physical_endpoints: tuple[str, ...] = ()
    resource_identities: tuple[str, ...] = ()
    topology: Mapping[str, object] = field(default_factory=dict)
    node_id: str | None = None
    communication_kind: CommunicationKind | None = None
    layer_type: LayerType | None = None
    original_token_count: int | None = None
    assignment_count: int | None = None
    weight_dtype: str | None = None
    activation_dtype: str | None = None
    kv_cache_dtype: str | None = None
    a_to_f_dtype: str | None = None
    f_to_a_dtype: str | None = None
    logical_stage_id: str | None = None
    leg_id: str | None = None
    source_endpoint: RankEndpoint | None = None
    target_endpoint: RankEndpoint | None = None
    participant_endpoints: tuple[RankEndpoint, ...] = ()
    tensor_slices: tuple[TensorSlice, ...] = ()
    source_layout: TensorLayout | None = None
    target_layout: TensorLayout | None = None
    fabric: str | None = None
    resource_group: str | None = None
    resource_lane: str | None = None
    logical_input_bytes_per_rank: tuple[tuple[int, int], ...] = ()
    logical_output_bytes_per_rank: tuple[tuple[int, int], ...] = ()
    routing_edges: tuple[RoutingEdge, ...] = ()
    transport_backend: str = "unspecified"
    local_fraction: float | None = None
    remote_fraction: float | None = None
    load_imbalance: float = 1.0
    destination_redistribution: bool = False
    collective_algorithm: str = "ring"


@dataclass(frozen=True)
class ServiceEstimate:
    service_duration: float
    source_id: str
    payload_bytes: int | None = None
    dataset_version: str = "test-stub"
    match_type: MatchType = "exact"
    details: Mapping[str, object] = field(default_factory=dict)


class ComputeLatencyProvider(Protocol):
    def estimate(self, query: ComputeQuery) -> ServiceEstimate: ...


class TransferLatencyProvider(Protocol):
    def estimate(self, query: TransferQuery) -> ServiceEstimate: ...


def resolve_latency_providers(
    af_config,
    compute_provider: ComputeLatencyProvider | None = None,
    transfer_provider: TransferLatencyProvider | None = None,
) -> tuple[ComputeLatencyProvider | None, TransferLatencyProvider | None]:
    """Validate the provider selection made by ``af.latency_provider``.

    ``injected`` returns the caller's providers unchanged. ``operator_table``
    rejects injected providers and returns ``(None, None)``: the providers need
    the hardware catalog, the resolved model and the worker placement, so
    :class:`TokenSim.scheduler.engine.LLMEngine` builds them via
    :func:`TokenSim.latency.rank.operator_table.build_rank_providers`.
    """
    if af_config.latency_provider == "injected":
        return compute_provider, transfer_provider
    if af_config.latency_provider != "operator_table":
        raise ValueError(
            f"unsupported af.latency_provider={af_config.latency_provider!r}"
        )
    if compute_provider is not None or transfer_provider is not None:
        raise ValueError(
            "AF operator_table configuration cannot be combined with injected "
            "latency providers"
        )
    return None, None
