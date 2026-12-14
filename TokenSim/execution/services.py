"""Host preparation, submission and shared-resource services."""

from __future__ import annotations

import simpy

from TokenSim.deployment.planning.batching import Microbatch
from TokenSim.latency.calibration.host import COMPUTE_CALL_FIELDS, MESSAGE_CALL_FIELDS
from TokenSim.latency.rank.queries import ServiceEstimate
from TokenSim.trace.rank_metrics import RankTraceEvent


def host_cost_us(executor, name, block=None, *, tokens=None):
    fallback = getattr(executor.cluster_config.af.communication_timing, name, 0.0)
    if executor.overhead_profile is None:
        return fallback
    count = tokens if tokens is not None else block.token_count
    return executor.overhead_profile.cost(name, count, fallback)


def native_call_cost_field(executor, step, action):
    if action == "compute":
        if (
            step.operation == "router_topk"
            and executor.overhead_profile is not None
            and "compute_f_moe_block_us" in executor.overhead_profile.document["costs"]
        ):
            return "compute_f_moe_block_us"
        field = COMPUTE_CALL_FIELDS.get(step.operation)
        fallback = "compute_submit_us"
    else:
        backend = step.metadata.get("transport_backend", "pynccl")
        field = MESSAGE_CALL_FIELDS.get((backend, step.direction, action))
        fallback = "host_submit_us" if action == "send" else "host_receive_submit_us"
    if (
        executor.overhead_profile is not None
        and field in executor.overhead_profile.document["costs"]
    ):
        return field
    return fallback


def host_cost_provenance(executor, name, *, tokens):
    """Materialized per-call cost, distinct from whole-engine validation."""
    profile = executor.overhead_profile
    covered = profile is not None and name in profile.document["costs"]
    explicit = (
        name in executor.cluster_config.af.communication_timing._explicit_cost_fields
    )
    measured = covered and profile.document["evidence"]["kind"] == "measured"
    return dict(
        value_us=host_cost_us(executor, name, tokens=tokens),
        unit="us",
        calibrated=measured,
        origin=(
            "measured_profile"
            if measured
            else (
                "synthetic_test_profile"
                if covered
                else "manual_assumption" if explicit else "unmeasured_default"
            )
        ),
        profile_id=profile.document["profile_id"] if covered else None,
        profile_fingerprint=profile.fingerprint if covered else None,
        coverage=(list(profile.document["costs"][name]["coverage"]) if covered else []),
        validation_status=(
            profile.document["evidence"]["validation_status"] if covered else None
        ),
    )


def run_receiver_submit(
    executor,
    block,
    layer_id,
    step,
    node_id,
    duration,
    cost_field="host_receive_submit_us",
):
    try:
        prepared = yield from wait_step_preparation(
            executor, block, (step.physical_workers[-1],)
        )
        control = executor._native_controls.get(block.iteration_id)
        if (
            control is not None
            and step.direction == "a_to_f"
            and step.metadata.get("message_class") != "control"
        ):
            yield control["f_ready"]
            prepared = (*prepared, control["f_node"])
        yield from run_communication_host_stage(
            executor,
            block,
            layer_id,
            step,
            node_id,
            tuple(dict.fromkeys((*step.predecessor_ids, *prepared))),
            (step.physical_workers[-1],),
            duration,
            "host_submit",
            details={
                "cost_field": cost_field,
                "cost_scope": "per_receive_call",
                "calibrated": False,
            },
        )
    except simpy.Interrupt:
        return


def wait_step_preparation(executor, block, identities):
    preparations = executor._step_preparation.get(block.iteration_id, {})
    selected = [preparations[x] for x in identities if x in preparations]
    if selected:
        yield executor.env.all_of([event for event, _ in selected])
    return tuple(node_id for _, node_id in selected)


def run_communication_host_stage(
    executor,
    block,
    layer_id,
    step,
    node_id,
    predecessors,
    participants,
    duration,
    event_type,
    details=None,
):
    """Run host service without holding the communication fabric."""
    keyed = executor.resources.host_resources_for(participants)
    if len(keyed) > 1:
        # Each participating host submits independently. Acquiring all hosts
        # before starting service would hold an idle host behind a busy peer.
        child_ids = tuple(f"{node_id}:host:{identity}" for identity in participants)
        children = [
            executor.env.process(
                run_communication_host_stage(
                    executor,
                    block,
                    layer_id,
                    step,
                    child_id,
                    predecessors,
                    (identity,),
                    duration,
                    event_type,
                    details,
                )
            )
            for identity, child_id in zip(participants, child_ids)
        ]
        try:
            yield executor.env.all_of(children)
        except simpy.Interrupt:
            for child in children:
                if child.is_alive:
                    child.interrupt("AF collective host stage cancelled")
            raise
        # Retain the original DAG completion identity as a zero-cost barrier.
        predecessors = child_ids
        duration = 0.0
        event_type = "synchronize"
    estimate = ServiceEstimate(
        duration,
        (
            f"profile:{executor.overhead_profile.fingerprint}:{details['cost_field']}"
            if executor.overhead_profile is not None
            and details
            and details.get("cost_field") in executor.overhead_profile.document["costs"]
            else "assumption:communication-host-cost"
        ),
        dataset_version="communication-timing-config",
        details=(
            {
                "communication_operation": step.operation,
                "timing_scope": (
                    executor.overhead_profile.document["timing_scope"]
                    if executor.overhead_profile is not None
                    else "host_service"
                ),
                "fixed_cost_us": duration * 1e6,
                "host_resource_scope": (
                    executor.cluster_config.af.communication_timing.host_resource_scope
                ),
                **(details or {}),
                **(
                    {"host_profile": executor.overhead_profile.describe()}
                    if executor.overhead_profile is not None
                    else {}
                ),
                **(
                    {
                        "effective_cost": host_cost_provenance(
                            executor, details["cost_field"], tokens=block.token_count
                        ),
                        "calibrated": host_cost_provenance(
                            executor, details["cost_field"], tokens=block.token_count
                        )["calibrated"],
                    }
                    if details and details.get("cost_field")
                    else {}
                ),
            }
            if executor.trace.enabled
            else {}
        ),
    )
    ready, start, end, _ = yield from run_resources_stage(
        executor,
        block,
        layer_id,
        node_id,
        tuple(resource for _, resource in keyed),
        lambda: estimate,
    )
    if executor.trace.enabled:
        executor.trace.record(
            RankTraceEvent(
                iteration_id=block.iteration_id,
                block_id=block.block_id,
                layer_id=layer_id,
                phase=block.phase,
                event_type=event_type,
                operation=event_type,
                direction=step.direction,
                resource_id=keyed[0][0],
                resource_ids=tuple(key for key, _ in keyed),
                ready_at=ready,
                start_at=start,
                end_at=end,
                queue_duration=start - ready,
                service_duration=end - start,
                request_count=block.request_count,
                token_count=block.token_count,
                source_id=estimate.source_id,
                dataset_version=estimate.dataset_version,
                details=estimate.details,
                node_id=node_id,
                predecessor_ids=predecessors,
                logical_stage_id=step.logical_stage_id,
                leg_id=step.leg_id,
                source_domain=step.source_domain,
                target_domain=step.target_domain,
                layer_type=step.layer_type,
                physical_endpoints=participants,
            )
        )
    executor.active_stages.pop((block.iteration_id, block.block_id, node_id), None)


def run_resources_stage(
    executor,
    block: Microbatch,
    layer_id: int,
    stage: str,
    resources: tuple[simpy.Resource, ...],
    estimate_factory,
):
    ready_at = executor.env.now
    executor._set_active_stage(block, layer_id, stage, ready_at)
    estimate = estimate_factory()
    requests = (
        [resource.request() for resource in resources]
        if estimate.service_duration > 0
        else []
    )
    try:
        if requests:
            yield executor.env.all_of(requests)
        start_at = executor.env.now
        executor._set_active_stage(block, layer_id, stage, ready_at, start_at)
        yield executor.env.timeout(estimate.service_duration)
        end_at = executor.env.now
    finally:
        for resource, request in zip(resources, requests):
            if request.triggered:
                resource.release(request)
            else:
                request.cancel()
        executor.active_stages.pop((block.iteration_id, block.block_id, stage), None)
    return ready_at, start_at, end_at, estimate
