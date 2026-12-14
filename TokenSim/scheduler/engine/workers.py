"""Bind physical ranks, scheduler ownership and shared service resources."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

from TokenSim.execution.executor import Executor
from TokenSim.comm.resources import ResourceRegistry
from TokenSim.config.config import WorkerConfig
from .worker import LLMWorker
from .replicas import bind_ordinary_replicas
from .bindings import ComputeRank

if TYPE_CHECKING:
    from TokenSim.latency.rank.queries import (
        ComputeLatencyProvider,
        TransferLatencyProvider,
    )


def initialize_workers(
    engine,
    kv_transfer_config,
    worker_configs,
    compute_provider,
    transfer_provider,
    dtype,
):
    config = engine.config
    env, hardware, cluster_config = engine.env, engine.hardware, engine.cluster_config
    dtype = dtype or engine.model_spec.activation_dtype
    engine.replica_block_managers: dict[tuple[str, int], ReplicaKVBlockManager] = {}
    resources = (
        ResourceRegistry(env, cluster_config, worker_configs, engine.placement)
        if engine.rank_layout is not None
        else None
    )
    engine.af_iteration_summaries: list[dict[str, Any]] = []
    engine.af_iteration_count = 0
    engine.af_warmup_iteration_count = 0
    engine.workers: list[LLMWorker | ComputeRank] = []
    engine.request_workers: list[LLMWorker] = []
    for worker_id, worker_config in enumerate(worker_configs):
        physical_identity = (
            worker_config.physical_worker_ref.identity
            if worker_config.physical_worker_ref is not None
            else None
        )
        runtime_bindings = (
            engine.rank_layout.bindings_for_physical(physical_identity)
            if engine.rank_layout is not None and physical_identity is not None
            else ()
        )
        runtime_state = (
            engine.rank_layout.physical_state(physical_identity)
            if runtime_bindings and engine.rank_layout is not None
            else None
        )
        prefill = "prefill" in worker_config.capabilities
        decode = (
            "decode_full" in worker_config.capabilities
            if engine.rank_layout is None
            else any(b.is_scheduler_leader for b in runtime_bindings)
        )
        if prefill or decode:
            replica = (
                engine.rank_layout.scheduler_replica_for_physical(physical_identity)
                if engine.rank_layout is not None and decode
                else None
            )
            if replica is not None:
                from TokenSim.block.replica_kv import ReplicaKVBlockManager
                from TokenSim.deployment.layout.topology import ReplicaCacheConfig

                if engine.rank_layout.compressed_kv_layout is not None:
                    from TokenSim.block.hybrid.replica import (
                        CompressedReplicaKV,
                        cache_configuration,
                    )

                    block_manager = CompressedReplicaKV(engine.rank_layout, replica)
                    cache_config_override = cache_configuration(
                        engine.rank_layout, replica
                    )
                else:
                    block_manager = ReplicaKVBlockManager.from_plan(
                        engine.rank_layout, replica
                    )
                    cache_config_override = ReplicaCacheConfig.from_plan(
                        engine.rank_layout, replica
                    )
                engine.replica_block_managers[replica.replica_key] = block_manager
                worker_parallel_config = engine.rank_layout.domain_runtime(
                    replica.domain
                ).parallel_config()
            else:
                block_manager = None
                cache_config_override = None
                worker_parallel_config = (
                    worker_config.parallel_config or engine.parallel_config
                )
            from TokenSim.moe import build_expert_placement

            worker_experts = (
                build_expert_placement(
                    engine.moe_config,
                    worker_parallel_config,
                    total_layers=engine.model_spec.num_layers,
                )
                if worker_config.parallel_config is not None
                else engine.expert_placement
            )
            worker = LLMWorker(
                env=env,
                id=worker_id,
                engine=engine,
                worker_config=worker_config,
                kv_transfer_config=worker_config.kv_transfer or kv_transfer_config,
                hardware=hardware,
                model_spec=engine.model_spec,
                placement=engine.placement,
                parallel_config=worker_parallel_config,
                moe_config=engine.moe_config,
                expert_placement=worker_experts,
                kv_cache_capacity_tokens_per_dp_rank=cluster_config.effective_kv_cache_capacity_per_dp_rank(
                    worker_parallel_config
                ),
                runtime_role=(
                    "hybrid"
                    if prefill and decode
                    else "prefill" if prefill else "decode"
                ),
                cache_config_override=cache_config_override,
                block_manager=block_manager,
                runtime_bindings=runtime_bindings,
                runtime_state=runtime_state,
            )
            engine.request_workers.append(worker)
        else:
            worker = ComputeRank(
                env,
                worker_id,
                worker_config,
                runtime_bindings=runtime_bindings,
                runtime_state=runtime_state,
            )
        engine.workers.append(worker)
    bind_ordinary_replicas(engine.request_workers)
    for worker in engine.request_workers:
        worker.connector.bind_runtime(worker)
        worker.parallel_communicator.workers = engine.workers

    recorder = None
    if engine.rank_layout is not None:
        compute_provider, transfer_provider = _resolve_providers(
            engine,
            compute_provider,
            transfer_provider,
            worker_configs,
            dtype=dtype,
            operator_backend=config.operator_backend,
            latency_fallback=config.latency_fallback,
            latency_backend_type=config.latency_backend_type,
        )
        from TokenSim.trace.archive import ArchivedTraceRecorder
        from TokenSim.trace.recorder import TraceRecorder
        from TokenSim.trace.transient import ValidationTraceRecorder

        options = config.trace
        capacities = resources.resource_capacities() if options.enabled else None
        recorder = (
            ValidationTraceRecorder(capacities)
            if options.mode == "validate"
            else (
                ArchivedTraceRecorder(resource_capacities=capacities)
                if options.mode == "full"
                else TraceRecorder(False)
            )
        )
        recorder.validate_on_completion = options.validate
    engine.executor = Executor(
        plan=engine.plan,
        env=env,
        cluster_config=cluster_config,
        worker_configs=worker_configs,
        compute_provider=compute_provider,
        transfer_provider=transfer_provider,
        model_id=engine.model_spec.model_id,
        dtype=dtype,
        total_layers=engine.model_spec.num_layers,
        hidden_size=engine.model_spec.hidden_size,
        resources=resources,
        moe_config=engine.moe_config,
        random_seed=config.random_seed,
        runtime_plan=engine.rank_layout,
        model=engine.model_spec,
        trace_recorder=recorder,
    )

    if engine.plan.deployment.cluster is None and (
        engine.plan.disaggregated or engine.plan.uses_operations
    ):
        from TokenSim.execution.operations import bind_operations

        bind_operations(engine.executor, engine)


def _resolve_providers(
    engine,
    compute_provider: ComputeLatencyProvider | None,
    transfer_provider: TransferLatencyProvider | None,
    worker_configs: list[WorkerConfig],
    *,
    dtype: str,
    operator_backend: str | None,
    latency_fallback: str,
    latency_backend_type: str,
) -> tuple[ComputeLatencyProvider | None, TransferLatencyProvider | None]:
    """Build operator-table providers unless the caller injected both."""
    af_config = engine.cluster_config.af
    if af_config.latency_provider != "operator_table" or (
        compute_provider is not None and transfer_provider is not None
    ):
        return compute_provider, transfer_provider
    from TokenSim.latency.rank.operator_table import (
        build_rank_providers,
    )

    built_compute, built_transfer = build_rank_providers(
        hardware=engine.hardware,
        model=engine.model_spec,
        cluster_config=engine.cluster_config,
        worker_configs=worker_configs,
        placement=engine.placement,
        dtype=dtype,
        operator_backend=af_config.operator_backend or operator_backend,
        fallback=af_config.latency_fallback or latency_fallback,
        latency_backend_type=latency_backend_type,
    )
    return compute_provider or built_compute, transfer_provider or built_transfer
