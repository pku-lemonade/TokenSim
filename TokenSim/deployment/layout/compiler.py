"""Compile a rank layout from a model, cluster and memory constraints."""

from __future__ import annotations

from typing import Any

from TokenSim.config.cluster_config import ClusterConfig, WorkerConfig
from TokenSim.config.model_config import ModelSpec
from TokenSim.config.validation import integer, number
from TokenSim.deployment.layout.admission import compile_replicas
from TokenSim.deployment.layout.compressed import compressed_layout
from TokenSim.deployment.layout.destinations import compile_partial_destinations
from TokenSim.deployment.layout.memory import (
    _compile_physical_states,
)
from TokenSim.deployment.layout.plan import RankLayout
from TokenSim.deployment.layout.ranks import compile_rank_components
from TokenSim.deployment.layout.records import (
    DomainLayout,
    LayerLayout,
    RankBinding,
    TensorOwnership,
)
from TokenSim.deployment.layout.topology import (
    _compile_collective_plans,
    _compile_dtypes,
    _compile_request_owners,
    _tensor_interval,
    _validate_parallel_shapes,
)
from TokenSim.dtypes import dtype_size_bytes
from TokenSim.errors import ConfigurationError
from TokenSim.hardware.domains import physical_domain_config

DEFAULT_KV_WATERMARK = 0.01


def compile_rank_layout(
    *,
    cluster_config: ClusterConfig,
    worker_configs: list[WorkerConfig],
    model: Any,
    hardware: Any,
    block_size: int,
    dtype: str = "bf16",
    watermark: float = DEFAULT_KV_WATERMARK,
    usable_memory_fraction: float = 1.0,
    kv_cache_capacity_tokens_per_dp_rank: int | None = None,
    kv_cache_capacity_tokens_total: int | None = None,
) -> RankLayout:
    per_rank, total = _capacity_limits(
        cluster_config,
        block_size=block_size,
        watermark=watermark,
        usable_memory_fraction=usable_memory_fraction,
        kv_cache_capacity_tokens_per_dp_rank=kv_cache_capacity_tokens_per_dp_rank,
        kv_cache_capacity_tokens_total=kv_cache_capacity_tokens_total,
    )
    compressed_kv, effective_dtypes, link_dtypes = _execution_settings(
        cluster_config, model, block_size, dtype
    )
    mla = model.mla_dimensions if model.attention_type == "mla" else None
    kv_heads = 1 if mla else model.num_key_value_heads
    layers = _layer_layouts(cluster_config, model, mla, kv_heads)
    domain_configs, domains = _domain_layouts(cluster_config)
    bindings, physical_states = _physical_layout(
        cluster_config,
        worker_configs=worker_configs,
        hardware=hardware,
        model=model,
        domain_configs=domain_configs,
        layers=layers,
        block_size=block_size,
        effective_dtypes=effective_dtypes,
        mla=mla,
        usable_memory_fraction=usable_memory_fraction,
    )
    binding_by_key = {binding.rank_key: binding for binding in bindings}
    replicas = compile_replicas(
        domain_configs,
        binding_by_key,
        physical_states,
        block_size=block_size,
        watermark=watermark,
        compressed_kv=compressed_kv,
        kv_cache_capacity_tokens_per_dp_rank=per_rank,
        kv_cache_capacity_tokens_total=total,
    )
    tensor_ownerships = _tensor_ownerships(bindings, domains, model.hidden_size)
    request_owners = _compile_request_owners(cluster_config, bindings)
    partial_destinations = compile_partial_destinations(
        cluster_config, tensor_ownerships, model.num_layers
    )
    collective_plans = _compile_collective_plans(cluster_config, binding_by_key)

    plan = RankLayout(
        hyper_residual_multiplier=model.components.hc_mult if model.components else 1,
        compressed_kv_layout=compressed_kv,
        mla=mla,
        schema_version="3.0",
        component_weight_dtypes=tuple(sorted(model.operator_dtypes.items())),
        model=model.model_id,
        block_size=block_size,
        effective_dtypes=effective_dtypes,
        total_layers=model.num_layers,
        hidden_size=model.hidden_size,
        num_attention_heads=model.num_attention_heads,
        num_kv_heads=kv_heads,
        head_dim=model.head_dim,
        num_experts=(model.moe.num_experts if model.moe.enabled else 0),
        domains=domains,
        rank_bindings=tuple(
            sorted(bindings, key=lambda binding: (binding.domain, binding.domain_rank))
        ),
        replicas=tuple(
            sorted(replicas, key=lambda replica: (replica.domain, replica.dp_rank))
        ),
        physical_states=tuple(physical_states),
        layers=layers,
        request_owners=request_owners,
        tensor_ownerships=tensor_ownerships,
        partial_destinations=partial_destinations,
        collective_plans=collective_plans,
        link_effective_dtypes=link_dtypes,
    )
    plan.validate()
    return plan


def _capacity_limits(
    cluster_config,
    block_size,
    watermark,
    usable_memory_fraction,
    kv_cache_capacity_tokens_per_dp_rank,
    kv_cache_capacity_tokens_total,
):
    number(usable_memory_fraction, "gpu_memory_utilization", positive=True, maximum=1)
    if (
        kv_cache_capacity_tokens_per_dp_rank is None
        and kv_cache_capacity_tokens_total is None
    ):
        kv_cache_capacity_tokens_per_dp_rank = (
            cluster_config.kv_cache_capacity_tokens_per_dp_rank
        )
        kv_cache_capacity_tokens_total = cluster_config.kv_cache_capacity_tokens_total
    if (
        kv_cache_capacity_tokens_per_dp_rank is not None
        and kv_cache_capacity_tokens_total is not None
    ):
        raise ConfigurationError(
            "AF KV total and per-replica limits are mutually exclusive"
        )
    if kv_cache_capacity_tokens_total is not None:
        integer(
            kv_cache_capacity_tokens_total,
            "KV cache total capacity",
            minimum=block_size,
        )
    if kv_cache_capacity_tokens_per_dp_rank is not None:
        integer(
            kv_cache_capacity_tokens_per_dp_rank,
            "KV cache capacity",
            minimum=block_size,
        )
    if not cluster_config.af.enabled:
        raise ConfigurationError("AF runtime plan requires af.enabled=true")
    physical_domain_config(cluster_config.af)
    if not 0 <= watermark < 1:
        raise ConfigurationError("AF runtime watermark must be in [0, 1)")
    return kv_cache_capacity_tokens_per_dp_rank, kv_cache_capacity_tokens_total


def _execution_settings(cluster_config, model, block_size, dtype):
    if not isinstance(model, ModelSpec):
        raise ConfigurationError(
            f"AF runtime plan requires a ModelSpec, got {type(model).__name__}"
        )
    compressed_kv = compressed_layout(
        model, block_size, cluster_config.af.af_block_size
    )
    if compressed_kv is not None and not cluster_config.af.max_inflight_blocks:
        raise ConfigurationError(
            "compressed AF requires finite max_inflight_blocks for activation admission"
        )
    moe_config = model.moe
    if cluster_config.af.execution_protocol == "vllm_afd":
        if (
            not moe_config.enabled
            or moe_config.num_shared_experts
            or moe_config.num_moe_layers != model.num_layers
        ):
            raise ConfigurationError(
                "vllm_afd requires an all-MoE model without shared experts"
            )
        domains = tuple(cluster_config.execution_domains.values())
        if len(domains) != 2 or any(
            domain.parallel.tensor_parallel_size != 1
            or domain.parallel.pipeline_parallel_size != 1
            or domain.parallel.expert_parallel_size != 1
            for domain in domains
        ):
            raise ConfigurationError("vllm_afd requires TP=PP=EP=1")
        a_domain, f_domain = cluster_config.af_domains
        if f_domain.parallel.data_parallel_size != 1:
            raise ConfigurationError("vllm_afd requires one F service replica")
        if (
            cluster_config.af.communication_timing.native_control_enabled
            and a_domain.parallel.data_parallel_size != 1
        ):
            raise ConfigurationError("vllm_afd native control requires 1A1F")
    effective_dtypes, link_dtypes = _compile_dtypes(cluster_config, model, dtype)
    if cluster_config.af.execution_protocol == "vllm_afd" and any(
        value != "bf16" for value in model.operator_dtypes.values()
    ):
        raise ConfigurationError("vllm_afd requires BF16 component weights")
    return compressed_kv, effective_dtypes, link_dtypes


def _layer_layouts(cluster_config, model, mla, kv_heads):
    moe_config = model.moe
    hidden = model.hidden_size
    total_layers = model.num_layers
    attention_heads = model.num_attention_heads
    head_dim = model.head_dim
    intermediate = model.intermediate_size
    moe_intermediate = moe_config.moe_intermediate_size or intermediate
    shared_intermediate = moe_intermediate * (
        moe_config.num_shared_experts if moe_config.enabled else 0
    )
    vocab_size = model.vocab_size
    if vocab_size < 1:
        raise ConfigurationError("AF runtime vocabulary size must be positive")

    moe_layer_ids = set(moe_config.moe_layer_indices(total_layers))
    if moe_config.enabled and len(moe_layer_ids) != moe_config.num_moe_layers:
        raise ConfigurationError(
            "AF runtime MoE layer metadata exceeds the model layer range: "
            f"declared={moe_config.num_moe_layers}, resolved={len(moe_layer_ids)}, "
            f"total_layers={total_layers}"
        )
    layers = tuple(
        LayerLayout(
            layer_id=layer_id,
            attention_window=model.attention_window(layer_id),
            mla=mla,
            tie_word_embeddings=model.tie_word_embeddings,
            layer_type="moe" if layer_id in moe_layer_ids else "dense",
            hidden_size=hidden,
            num_attention_heads=attention_heads,
            num_kv_heads=(
                kv_heads
                if mla
                else model.attention_geometry(layer_id).num_key_value_heads
            ),
            head_dim=model.attention_geometry(layer_id).head_dim,
            k_eq_v=model.attention_geometry(layer_id).k_eq_v,
            dense_intermediate_size=intermediate,
            routed_intermediate_size=moe_intermediate,
            shared_intermediate_size=(
                shared_intermediate if layer_id in moe_layer_ids else 0
            ),
            num_experts=(moe_config.num_experts if layer_id in moe_layer_ids else 0),
            top_k=(moe_config.num_experts_per_tok if layer_id in moe_layer_ids else 1),
            num_shared_experts=(
                moe_config.num_shared_experts if layer_id in moe_layer_ids else 0
            ),
        )
        for layer_id in range(total_layers)
    )
    _validate_parallel_shapes(
        cluster_config=cluster_config,
        hidden=hidden,
        attention_heads=attention_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        mla_cache_width=mla.cache_width if mla else 0,
        intermediate=intermediate,
        moe_intermediate=moe_intermediate,
        shared_intermediate=shared_intermediate,
        has_dense=any(layer.layer_type == "dense" for layer in layers),
        has_moe=bool(moe_layer_ids),
    )
    return layers


def _domain_layouts(cluster_config):
    domain_configs = tuple(
        domain
        for domain in cluster_config.af.execution_domains
        if domain.capability in {"af_attention", "af_ffn"}
    )
    domains = tuple(
        DomainLayout(
            name=domain.name,
            capability=domain.capability,
            pipeline_parallel_size=domain.parallel.pipeline_parallel_size,
            pipeline_layer_counts=domain.parallel.pipeline_layer_counts,
            tensor_parallel_size=domain.parallel.tensor_parallel_size,
            data_parallel_size=domain.parallel.data_parallel_size,
            expert_parallel_size=(
                domain.expert_parallel.expert_parallel_size
                if domain.capability == "af_ffn"
                else 1
            ),
            expert_placement_strategy=domain.parallel.expert_placement_strategy,
            expert_parallel_mode=domain.expert_parallel.mode,
            expert_tensor_parallel_size=(
                domain.expert_parallel.expert_tensor_parallel_size
            ),
        )
        for domain in domain_configs
    )
    return domain_configs, domains


def _physical_layout(
    cluster_config,
    worker_configs,
    hardware,
    model,
    domain_configs,
    layers,
    block_size,
    effective_dtypes,
    mla,
    usable_memory_fraction,
):
    hidden = model.hidden_size
    weight_bytes = dtype_size_bytes(effective_dtypes.weight_dtype, role="weight_dtype")
    kv_bytes = dtype_size_bytes(effective_dtypes.kv_cache_dtype, role="kv_cache_dtype")
    worker_by_physical = {
        worker.physical_worker_ref.identity: worker
        for worker in worker_configs
        if worker.physical_worker_ref is not None
    }
    preliminary, kv_by_rank = compile_rank_components(
        domains=domain_configs,
        workers=worker_by_physical,
        model=model,
        layers=layers,
        hidden=hidden,
        intermediate_source="ModelSpec.intermediate_size",
        block_size=block_size,
        weight_bytes=weight_bytes,
        weight_dtype=effective_dtypes.weight_dtype,
        kv_bytes=kv_bytes,
        mla=mla,
        router_location=cluster_config.af.router_location,
    )

    physical_states = _compile_physical_states(
        preliminary=preliminary,
        kv_by_rank=kv_by_rank,
        worker_by_physical=worker_by_physical,
        hardware=hardware,
        usable_memory_fraction=usable_memory_fraction,
        cluster_config=cluster_config,
        moe_config=model.moe,
        hidden=hidden,
        effective_dtypes=effective_dtypes,
        model=model,
    )
    bindings = tuple(
        RankBinding(
            domain=item["domain"].name,
            capability=item["domain"].capability,
            instance=item["instance"],
            domain_rank=item["mapping"].domain_rank,
            tp_rank=item["mapping"].tp_rank,
            pp_rank=item["mapping"].pp_rank,
            dp_rank=item["mapping"].dp_rank,
            ep_rank=item["mapping"].ep_rank,
            physical_worker=item["mapping"].physical_worker,
            hardware=item["worker"].hardware,
            tp_group=item["tp_group"],
            ep_group=item["ep_group"],
            is_scheduler_leader=(
                item["domain"].capability == "af_attention"
                and item["mapping"].tp_rank == 0
                and item["mapping"].pp_rank == 0
            ),
            expert_ids=item["expert_ids"],
            component_ids=tuple(
                component.component_id for component in item["components"]
            ),
            kv_partition=kv_by_rank.get(
                (item["domain"].name, item["mapping"].domain_rank)
            ),
        )
        for item in preliminary
    )
    return bindings, physical_states


def _tensor_ownerships(bindings, domains, hidden):
    return tuple(
        TensorOwnership(
            domain=binding.domain,
            domain_rank=binding.domain_rank,
            dp_rank=binding.dp_rank,
            tp_rank=binding.tp_rank,
            physical_worker=binding.physical_identity,
            interval=_tensor_interval(
                hidden,
                next(
                    domain.tensor_parallel_size
                    for domain in domains
                    if domain.name == binding.domain
                ),
                binding.tp_rank,
            ),
            layout="sharded",
            canonical_producer=(binding.tp_rank == 0),
            retains_residual=(binding.capability == "af_attention"),
        )
        for binding in bindings
    )
