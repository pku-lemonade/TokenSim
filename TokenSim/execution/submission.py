"""Executor submission."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from TokenSim.deployment.planning.batching import (
    Iteration,
    request_batches,
    request_work,
    validate_submission,
)
from TokenSim.errors import ConfigurationError


def submit(
    executor,
    source_a_worker_id: int,
    requests: Sequence[Any],
) -> Iteration:
    if executor.plan_builder is None:
        raise ConfigurationError("AF submission requires a compiled runtime plan")
    requests = tuple(requests)
    phase = validate_submission(requests)
    if (
        executor.model is not None
        and executor.model.attention_type == "mla"
        and any(getattr(request, "needs_recompute", False) for request in requests)
    ):
        work = tuple(request_work(request) for request in requests)
        lengths = {request.context_len for request in requests}
        if len(lengths) != 1 or any(
            item.offset != 0 or item.queries != request.context_len
            for request, item in zip(requests, work)
        ):
            raise ConfigurationError(
                "MLA supports only full equal-length, unchunked recomputation"
            )
    executor.native_batches.check()
    executor.layer_barrier.check()
    request_batches(requests, executor.cluster_config.af.af_block_size)
    if executor.operation_profile is not None:
        executor.operation_profile.validate_workload(requests, phase)
    if executor.overhead_profile is not None:
        executor.overhead_profile.validate_workload(requests, phase)
    link = executor.cluster_config.af_link
    source_group = executor.resources.group_for_worker(source_a_worker_id)
    if source_group != link.attention_group:
        raise ConfigurationError(
            f"AF decode requires attention group "
            f"{link.attention_group!r}, but worker {source_a_worker_id} belongs to "
            f"{source_group!r}"
        )
    source_worker = executor.resources.worker(source_a_worker_id)
    if source_worker.physical_worker_ref is None:
        raise ConfigurationError(
            f"AF source worker {source_a_worker_id} has no physical identity"
        )
    source_identity = source_worker.physical_worker_ref.identity
    a_domain, f_domain = executor.cluster_config.af_domains
    a_instance = executor.plan_builder.instance_for_physical(a_domain, source_identity)
    owner_key = a_domain.name
    for request in requests:
        owners = getattr(request, "kv_owners", None)
        if owners is None:
            owners = {}
            request.kv_owners = owners
        previous = owners.get(owner_key)
        if previous is not None and previous != a_instance.name:
            raise ConfigurationError(
                f"request {request.id} AF decode owner is "
                f"{previous!r}, cannot move to {a_instance.name!r} without KV transfer"
            )
        owners[owner_key] = a_instance.name
    iteration_id = executor._next_iteration_id
    executor._next_iteration_id += 1
    layer_types = runtime_layer_types(executor)

    def placement_factory(_block_id, _block_requests):
        selection = executor.replica_selector.select_for_preselected_a(
            a_domain,
            f_domain,
            a_instance,
        )
        placement = executor.plan_builder.placement(
            source_identity, selection.f_service
        )
        if placement.a_instance != selection.a_owner.name:
            raise ConfigurationError(
                "AF scheduler owner changed while selecting the F service "
                f"replica: expected={selection.a_owner.name!r}, "
                f"actual={placement.a_instance!r}"
            )
        return placement

    def routing_snapshot_factory(
        snapshot_iteration_id,
        snapshot_phase,
        layer_id,
        block_requests,
        placement,
    ):
        if executor.expert_routing is None:
            raise ConfigurationError(
                f"AF runtime layer {layer_id} is MoE but no ExpertRouting "
                "configuration is available"
            )
        if executor.routing_replay is not None:
            block_requests = executor.routing_replay.requests_for(
                block_requests,
                phase=snapshot_phase,
                layer_id=layer_id,
                decode_step=routing_step(block_requests),
            )
        return executor.expert_routing.snapshot_for_layer(
            block_requests,
            iteration_id=snapshot_iteration_id,
            phase=snapshot_phase,
            decode_step=routing_step(block_requests),
            layer_id=layer_id,
            a_dp_rank=placement.a_dp_rank,
            a_tp_rank=canonical_a_tp_rank(executor, placement),
        )

    iteration = executor.builder.build(
        iteration_id=iteration_id,
        requests=requests,
        af_block_size=executor.cluster_config.af.af_block_size,
        source_a_worker_id=source_a_worker_id,
        link=link,
        placement_factory=placement_factory,
        layer_types=layer_types,
        routing_snapshot_factory=(
            routing_snapshot_factory if "moe" in layer_types.values() else None
        ),
    )
    executor.native_batches.register(iteration)
    executor.layer_barrier.register(iteration)
    if all(
        getattr(request, "measurement_phase", None) == "warmup" for request in requests
    ):
        iteration.run_phase = "warmup"
    observer = getattr(executor, "trace_observer", None)
    if observer is not None:
        observer.submit(source_a_worker_id, iteration)
    return iteration


def runtime_layer_types(executor) -> dict[int, str]:
    layer_types = {
        layer.layer_id: layer.layer_type for layer in executor.runtime_plan.layers
    }
    expected_ids = set(range(executor.total_layers))
    if set(layer_types) != expected_ids:
        raise ConfigurationError(
            "AF runtime layer metadata must cover every executor layer once: "
            f"expected={sorted(expected_ids)}, actual={sorted(layer_types)}"
        )
    return layer_types


def routing_step(requests: Sequence[Any]) -> int:
    steps = {int(getattr(request, "generation_idx", 0)) for request in requests}
    if not steps or min(steps) < 0:
        raise ConfigurationError(
            f"AF Decode steps must be non-negative; got {sorted(steps)}"
        )
    return min(steps)


def canonical_a_tp_rank(executor, placement) -> int:
    ownerships = executor.runtime_plan.ownerships_for_replica(
        placement.a_domain,
        placement.a_dp_rank,
    )
    canonical = tuple(item for item in ownerships if item.canonical_producer)
    if len(canonical) != 1:
        raise ConfigurationError(
            "AF runtime A replica must have exactly one canonical routing producer"
        )
    return canonical[0].tp_rank
