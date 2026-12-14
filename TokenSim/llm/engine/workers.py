"""Bind physical ranks, scheduler ownership and shared service resources."""

from __future__ import annotations

from typing import Any

from TokenSim.af.runtime.topology import AFCacheConfig
from TokenSim.af.providers.queries import AFComputeLatencyProvider
from TokenSim.af.providers.queries import AFTransferLatencyProvider
from TokenSim.af.execution.executor import Executor
from TokenSim.af.communication.resources import AFResourceRegistry
from TokenSim.af.runtime.plan import AFRuntimePlan
from TokenSim.af.runtime.compiler import compile_af_runtime_plan
from TokenSim.block.replica_kv import ReplicaKVBlockManager
from TokenSim.config.config import WorkerConfig
from TokenSim.errors import ConfigurationError
from .worker import LLMWorker
from .replicas import bind_ordinary_replicas
from .bindings import ComputeRank


def initialize_workers(
    engine,
    kv_transfer_config,
    worker_configs,
    af_compute_provider,
    af_transfer_provider,
    af_dtype,
):
    config = engine.config
    env, hardware, cluster_config = engine.env, engine.hardware, engine.cluster_config
    block_size = config.block_size
    operator_backend = config.operator_backend
    latency_fallback = config.latency_fallback
    latency_backend_type = config.latency_backend_type
    random_seed = config.random_seed
    af_dtype = af_dtype or engine.model_spec.activation_dtype
    if cluster_config.af.enabled and not any(
        "prefill" in worker.capabilities for worker in worker_configs
    ):
        raise ConfigurationError(
            "AF serving requires a complete-model worker with 'prefill' capability"
        )
    engine.af_runtime_plan: AFRuntimePlan | None = (
        compile_af_runtime_plan(
            cluster_config=cluster_config,
            worker_configs=worker_configs,
            model=engine.model_spec,
            hardware=hardware,
            block_size=block_size,
            dtype=af_dtype,
            usable_memory_fraction=config.gpu_memory_utilization,
        )
        if cluster_config.af.enabled
        else None
    )
    engine.af_replica_block_managers: dict[tuple[str, int], ReplicaKVBlockManager] = {}
    resources = (
        AFResourceRegistry(env, cluster_config, worker_configs, engine.placement)
        if cluster_config.af.enabled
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
            engine.af_runtime_plan.bindings_for_physical(physical_identity)
            if engine.af_runtime_plan is not None and physical_identity is not None
            else ()
        )
        runtime_state = (
            engine.af_runtime_plan.physical_state(physical_identity)
            if runtime_bindings and engine.af_runtime_plan is not None
            else None
        )
        prefill = "prefill" in worker_config.capabilities
        decode = (
            "decode_full" in worker_config.capabilities
            if engine.af_runtime_plan is None
            else any(b.is_scheduler_leader for b in runtime_bindings)
        )
        if prefill or decode:
            replica = (
                engine.af_runtime_plan.scheduler_replica_for_physical(physical_identity)
                if engine.af_runtime_plan is not None and decode
                else None
            )
            if replica is not None:
                block_manager = ReplicaKVBlockManager.from_plan(
                    engine.af_runtime_plan, replica
                )
                engine.af_replica_block_managers[replica.replica_key] = block_manager
                cache_config_override = AFCacheConfig.from_plan(
                    engine.af_runtime_plan, replica
                )
                if engine.af_runtime_plan.compressed_kv_layout is not None:
                    from TokenSim.block.hybrid.af_replica import (
                        CompressedReplicaKV,
                        cache_configuration,
                    )

                    block_manager = CompressedReplicaKV(engine.af_runtime_plan, replica)
                    engine.af_replica_block_managers[replica.replica_key] = (
                        block_manager
                    )
                    cache_config_override = cache_configuration(
                        engine.af_runtime_plan, replica
                    )
                worker_parallel_config = engine.af_runtime_plan.domain_runtime(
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

    engine.af_compute_provider: AFComputeLatencyProvider | None = None
    recorder = None
    if cluster_config.af.enabled:
        af_compute_provider, af_transfer_provider = _resolve_af_providers(
            engine,
            af_compute_provider,
            af_transfer_provider,
            worker_configs,
            af_dtype=af_dtype,
            operator_backend=operator_backend,
            latency_fallback=latency_fallback,
            latency_backend_type=latency_backend_type,
        )
        engine.af_compute_provider = af_compute_provider
        engine.af_transfer_provider = af_transfer_provider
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
        compute_provider=af_compute_provider,
        transfer_provider=af_transfer_provider,
        model_id=engine.model_spec.model_id,
        dtype=af_dtype,
        total_layers=engine.model_spec.num_layers,
        hidden_size=engine.model_spec.hidden_size,
        resources=resources,
        moe_config=engine.moe_config,
        random_seed=random_seed,
        runtime_plan=engine.af_runtime_plan,
        model=engine.model_spec,
        trace_recorder=recorder,
    )

    if engine.plan.deployment.cluster is None and (
        engine.plan.disaggregated or engine.plan.uses_operations
    ):
        from TokenSim.execution.operations import bind_operations

        bind_operations(engine.executor, engine)


def _resolve_af_providers(
    engine,
    compute_provider: AFComputeLatencyProvider | None,
    transfer_provider: AFTransferLatencyProvider | None,
    worker_configs: list[WorkerConfig],
    *,
    af_dtype: str,
    operator_backend: str | None,
    latency_fallback: str,
    latency_backend_type: str,
) -> tuple[AFComputeLatencyProvider | None, AFTransferLatencyProvider | None]:
    """Build operator-table providers unless the caller injected both."""
    af_config = engine.cluster_config.af
    if af_config.latency_provider != "operator_table" or (
        compute_provider is not None and transfer_provider is not None
    ):
        return compute_provider, transfer_provider
    from TokenSim.af.providers.operator_table import (
        build_operator_table_af_providers,
    )

    built_compute, built_transfer = build_operator_table_af_providers(
        hardware=engine.hardware,
        model=engine.model_spec,
        cluster_config=engine.cluster_config,
        worker_configs=worker_configs,
        placement=engine.placement,
        dtype=af_dtype,
        operator_backend=af_config.operator_backend or operator_backend,
        fallback=af_config.latency_fallback or latency_fallback,
        latency_backend_type=latency_backend_type,
    )
    return compute_provider or built_compute, transfer_provider or built_transfer
