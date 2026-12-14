"""Compile per-rank memory allocations and logical page limits."""

from dataclasses import replace
from math import ceil
from types import MappingProxyType

from TokenSim.config.cache_config import CacheConfig
from TokenSim.config.serving_domains import resolve_worker_config
from TokenSim.config.simulation import SimulationConfig
from TokenSim.config.speculative_execution import resolve_mtp_tokens
from TokenSim.errors import ConfigurationError
from TokenSim.moe import build_expert_placement

from .tensors import Budget, budgets
from .workspace import workspace


def compile_capacity(plan, hardware, settings, global_parallel, connector):
    model = plan.model
    mapped = plan.deployment.cluster is None
    memory, physical, limits, caches = {}, {}, {}, {}
    placements = {}
    strides = {}
    owners = {
        worker: (pool.name, rank // (pool.pp * pool.tp))
        for pool in plan.deployment.pools.values()
        if not mapped and pool.expert_parallel is None
        for rank, worker in enumerate(pool.devices)
    }
    scratch = {}
    if not (model.components or model.attention_type == "mla" or plan.rank_layout):
        phases = (plan.prefill, plan.decode)
        scratch = workspace(model, plan.deployment, phases, settings)
        if mapped:
            memory, physical, strides = budgets(
                model, plan.deployment, phases, hardware, settings, scratch
            )
    layout = plan.rank_layout
    states = {s.physical_identity: s for s in layout.physical_states} if layout else {}
    if layout:
        limits.update(
            (r.replica_key, r.logical_gpu_blocks)
            for r in layout.replicas
            if r.is_attention
        )
    for worker_id, worker_config in enumerate(plan.workers):
        index = plan.topology.device_index(worker_id) if mapped else worker_id
        ref = worker_config.physical_worker_ref
        state = states.get(ref.identity) if ref is not None else None
        if state is not None:
            memory[index] = Budget(
                state.model_bytes,
                state.protocol_buffer_bytes,
                state.kv_bytes_per_block // layout.block_size,
                state.capacity_bytes - state.model_bytes - state.protocol_buffer_bytes,
            )
            continue
        if worker_config.rank_info is None:
            continue
        config = resolve_worker_config(settings, worker_config.simulation_overrides)
        if model.components and config.max_num_batched_tokens is None:
            raise ConfigurationError(
                "hybrid KV allocation requires a finite prefill token budget"
            )
        parallel = worker_config.parallel_config or global_parallel
        rank = worker_config.rank_info
        key = (worker_config.name, rank.dp_rank)
        device = hardware.device(worker_config.hardware)
        kv_transfer_config = worker_config.kv_transfer or connector
        drafts = resolve_mtp_tokens(
            model, config.mtp_acceptance_length, config.mtp_num_speculative_tokens
        )
        if worker_config.name not in placements:
            placements[worker_config.name] = build_expert_placement(
                model.moe, parallel, total_layers=model.num_layers
            )
        experts = placements[worker_config.name]
        budget = memory.get(index)
        if budget is not None and (index, key) in strides:
            budget = replace(budget, kv_per_token=strides[index, key])
        cache = CacheConfig(
            config.block_size,
            device,
            model,
            parallel_config=parallel,
            rank_info=rank,
            expert_placement=experts,
            usable_memory_fraction=config.gpu_memory_utilization,
            # Uniform mapped limits already split the physical byte budget
            # among every owner that can simultaneously hold KV on this GPU.
            kv_cache_memory_bytes=(
                None if key in physical else config.kv_cache_memory_bytes
            ),
            placement_budget=budget,
            workspace_bytes=scratch.get(index, 0),
            pipeline_layer_counts=(
                plan.deployment.pools[worker_config.name].layer_counts
                if mapped
                else None
            ),
            page_limit=physical.get(key),
            max_num_batched_tokens=config.max_num_batched_tokens
            or SimulationConfig.max_num_batched_tokens,
            max_num_seqs=config.max_num_seqs,
            kv_cache_capacity_tokens_per_dp_rank=plan.cluster.effective_kv_cache_capacity_per_dp_rank(
                parallel
            ),
            moe_execution=(
                config.moe_execution
                if config.moe_execution is not None
                else {"backend": "generic"}
            ),
            attention_backend=config.attention_backend,
            speculative_tokens=drafts,
            runtime_memory_profile=config.runtime_memory_profile,
            runtime_memory_context={
                "operator_backend": worker_config.operator_backend
                or config.operator_backend,
                "mhc_backend": config.mhc_backend,
                "batching": config.batching,
                "dp_lockstep": config.dp_lockstep,
                "dp_sync_interval": config.dp_sync_interval,
                "kv_connector": kv_transfer_config.kv_connector,
                "kv_connector_extra_config": kv_transfer_config.kv_connector_extra_config,
            },
        )
        caches[worker_id] = cache
        if index not in memory:
            available = (
                cache.memory_budget["available_kv_bytes"]
                if cache.memory_budget
                else int(cache.usable_memory_bytes - cache.model_param_size)
            )
            memory[index] = Budget(
                ceil(cache.model_param_size),
                max(
                    0,
                    int(cache.usable_memory_bytes - cache.model_param_size - available)
                    + scratch.get(index, 0),
                ),
                cache.size_per_token,
                available,
            )
        group = key if mapped else owners.get(worker_id)
        if group is not None:
            limits[group] = min(
                limits.get(group, cache.num_gpu_blocks), cache.num_gpu_blocks
            )
    return replace(
        plan,
        budgets=MappingProxyType(memory),
        page_limits=MappingProxyType(limits),
        cache_configs=MappingProxyType(caches),
    )
