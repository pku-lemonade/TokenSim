"""Per-invocation readiness and communication execution."""

from __future__ import annotations

from dataclasses import dataclass

from TokenSim.config.protocol.links import AFLinkConfig
from TokenSim.deployment.planning.batching import Microbatch
from TokenSim.deployment.planning.nodes import ExecutionNode
from TokenSim.errors import ConfigurationError, SimulationStateError
from TokenSim.execution.readiness import TransferReadiness
from TokenSim.trace.rank_metrics import RankTraceEvent

from . import services, transport
from .estimates import estimate_service, transfer_query

_HOST_COLLECTIVES = frozenset(
    {"tp_collective", "all_reduce", "all_gather", "reduce_scatter"}
)


@dataclass(frozen=True, slots=True)
class _Submission:
    wire_node_id: str
    predecessors: tuple
    ready_at: float
    submitted_at: float
    wait_started_at: float
    peer_ready_at: float
    readiness_mode: str


def run_planned_communication(
    executor,
    block: Microbatch,
    layer_id: int,
    link: AFLinkConfig,
    step: ExecutionNode,
    transport_completed=None,
    input_readiness=None,
):
    is_control = step.metadata.get("message_class") == "control"
    binding = _resources(executor, link, step)
    query = transfer_query(
        executor, block, layer_id, link, step, binding[1], is_control=is_control
    )
    timing = executor.cluster_config.af.communication_timing
    estimate = estimate_service(
        executor, executor.transfer_provider, query, block, layer_id, step.operation
    )
    if timing.enabled and estimate.details.get("timing_scope") != "transport_service":
        raise SimulationStateError(
            "Separated communication requires timing_scope='transport_service'; "
            "legacy or eager intervals may include host gaps and queueing"
        )
    input_predecessors = (
        tuple(producer for producer, _ in input_readiness[0].values())
        if input_readiness
        else ()
    )

    submission = yield from _submit(executor, block, layer_id, step, input_predecessors)
    end_at = yield from _transfer(
        executor,
        block,
        layer_id,
        step,
        submission,
        binding,
        query,
        estimate,
        input_readiness,
        input_predecessors,
        is_control=is_control,
    )
    wire_node_id = submission.wire_node_id
    executor.active_stages.pop((block.iteration_id, block.block_id, wire_node_id), None)
    if transport_completed is not None and not transport_completed.triggered:
        transport_completed.succeed()
    if timing.enabled:
        yield from _finish(
            executor, block, layer_id, step, submission, end_at, is_control=is_control
        )
    executor.active_stages.pop((block.iteration_id, block.block_id, step.node_id), None)


def _resources(executor, link, step):
    binding_key = (
        link.name,
        step.direction,
        step.resource_group,
        step.resource_lane,
        (
            step.physical_workers
            if executor.cluster_config.af.transfer_topology_mode == "physical"
            or executor.resources.endpoint_resources is not None
            else ()
        ),
        step.network,
    )
    binding = executor._communication_resource_bindings.get(binding_key)
    if binding is None:
        keyed_resources = executor.resources.communication_resources_for_step(
            link,
            step.direction,
            step.resource_group,
            step.resource_lane,
            step.physical_workers,
            network=step.network,
        )
        resource_ids = tuple(
            executor.resources.format_link_resource(key) for key, _ in keyed_resources
        )
        binding = (keyed_resources, resource_ids)
        executor._communication_resource_bindings[binding_key] = binding
    if step.operation == "all_to_all" and (
        step.payload_bytes == 0 or len(step.physical_workers) == 1
    ):
        return (), ()
    return binding


def _submit(executor, block, layer_id, step, input_predecessors):
    timing = executor.cluster_config.af.communication_timing
    communication_ready_at = executor.env.now
    wire_node_id = step.node_id
    wire_predecessors = step.predecessor_ids
    if input_predecessors:
        input_ids = set(input_predecessors)
        wire_predecessors = tuple(
            key for key in wire_predecessors if key not in input_ids
        )
    submission_finished_at = executor.env.now
    receiver_process = None
    native_state = executor._native_controls.get(block.iteration_id, {})
    native_call = native_state.get("calls", {}).get(step.node_id)
    receiver_id = f"{step.node_id}:receive_submit"
    needs_receiver = (
        timing.enabled
        and step.direction in {"a_to_f", "f_to_a"}
        and (
            timing.host_receive_submit_us
            or timing.a_step_prepare_us
            or timing.f_step_prepare_us
            or timing.native_control_enabled
        )
    )
    if native_call is not None:
        receiver_process = native_call["receiver"]
    elif needs_receiver:
        receive_cost_field = services.native_call_cost_field(executor, step, "receive")
        receiver_process = executor.env.process(
            services.run_receiver_submit(
                executor,
                block,
                layer_id,
                step,
                receiver_id,
                services.host_cost_us(executor, receive_cost_field, block) / 1e6,
                receive_cost_field,
            )
        )
    if timing.enabled:
        submit_node_id = f"{step.node_id}:host_submit"
        is_collective = step.operation in _HOST_COLLECTIVES
        submitters = (
            step.physical_workers if is_collective else (step.physical_workers[0],)
        )
        try:
            send_cost_field = services.native_call_cost_field(executor, step, "send")
            yield from services.run_communication_host_stage(
                executor,
                block,
                layer_id,
                step,
                submit_node_id,
                wire_predecessors,
                submitters,
                services.host_cost_us(executor, send_cost_field, block) / 1e6,
                "host_submit",
                details={"cost_field": send_cost_field},
            )
        except BaseException:
            if receiver_process is not None and receiver_process.is_alive:
                receiver_process.interrupt("AF sender submission cancelled")
                yield receiver_process
            raise
        submission_finished_at = executor.env.now
        if native_call is not None:
            native_call["submitted"].succeed()
            if step.operation == "af_control_payload":
                native_state["a_ready"].succeed()
        wire_node_id = f"{step.node_id}:transport"
        wire_predecessors = (submit_node_id,)

    wait_started_at = executor.env.now
    readiness_mode = yield from _wait_for_peer(
        executor,
        block,
        layer_id,
        step,
        receiver_process,
        preposted=native_call is not None,
    )
    if receiver_process is not None:
        wire_predecessors = (*wire_predecessors, receiver_id)
    return _Submission(
        wire_node_id,
        wire_predecessors,
        communication_ready_at,
        submission_finished_at,
        wait_started_at,
        executor.env.now,
        readiness_mode,
    )


def _wait_for_peer(executor, block, layer_id, step, receiver_process, *, preposted):
    readiness_mode = "dag_dependencies_only"
    if receiver_process is not None:
        try:
            receiver_result = yield receiver_process
            if isinstance(receiver_result, Exception):
                raise receiver_result
        except BaseException:
            if receiver_process.is_alive:
                receiver_process.interrupt("AF receive submission cancelled")
                yield receiver_process
            raise
        readiness_mode = (
            "native_preposted_call_order" if preposted else "fixed_host_preparation"
        )
    if executor.transfer_readiness is not None:
        readiness = executor.transfer_readiness(block, layer_id, step)
        if not isinstance(readiness, TransferReadiness):
            raise SimulationStateError(
                "transfer_readiness must return TransferReadiness"
            )
        readiness_mode = "invocation_events"
        readiness_events = readiness.events(executor.env)
        if readiness_events:
            yield executor.env.all_of(readiness_events)
    return readiness_mode


def _transfer(
    executor,
    block,
    layer_id,
    step,
    submission,
    binding,
    query,
    estimate,
    input_readiness,
    input_predecessors,
    *,
    is_control,
):
    keyed_resources, resource_ids = binding
    wire_node_id, wire_predecessors = submission.wire_node_id, submission.predecessors
    multiple_phases = False
    if executor.cluster_config.af.transfer_topology_mode == "physical":
        if hasattr(executor.transfer_provider, "communication_plan"):
            plan = executor.transfer_provider.communication_plan(query)
            if executor.resources.node_by_worker != dict(
                executor.transfer_provider.node_by_worker
            ):
                raise ConfigurationError(
                    "provider and executor use different communication domain placement"
                )
            multiple_phases = len(plan.phases) > 1
            ready_at, start_at, end_at = yield from transport.run_domain_plan(
                executor,
                block,
                layer_id,
                step,
                wire_node_id,
                wire_predecessors,
                plan,
                input_readiness,
            )
            resource_ids = tuple(
                sorted({key for phase in plan.phases for key in phase.resource_ids})
            )
        else:
            ready_at, start_at, end_at = (
                yield from executor.resources.domain_scheduler.run(
                    resource_ids,
                    estimate.service_duration,
                    (block.iteration_id, block.block_id, layer_id, wire_node_id),
                )
            )
    else:
        ready_at, start_at, end_at, estimate = (
            yield from executor.transport_effects.run(
                block,
                layer_id,
                step,
                estimate,
                lambda: transport.run_flat_transport(
                    executor,
                    block,
                    layer_id,
                    wire_node_id,
                    keyed_resources,
                    resource_ids,
                    estimate,
                ),
            )
        )
    if (
        estimate.payload_bytes is not None
        and step.payload_bytes is not None
        and estimate.payload_bytes != step.payload_bytes
    ):
        raise SimulationStateError(
            f"AF provider payload mismatch for node={step.node_id}: "
            f"planned={step.payload_bytes}, returned={estimate.payload_bytes}"
        )
    if executor.trace.enabled:
        predecessors = (
            tuple(f"{wire_node_id}:phase:{phase.phase_id}" for phase in plan.phases)
            if multiple_phases
            else tuple(dict.fromkeys((*wire_predecessors, *input_predecessors)))
        )
        _record(
            executor,
            block,
            layer_id,
            step,
            submission,
            query,
            estimate,
            predecessors,
            resource_ids,
            ready_at=ready_at,
            start_at=start_at,
            end_at=end_at,
            multiple_phases=multiple_phases,
            is_control=is_control,
        )
    return end_at


def _event_type(operation, *, multiple_phases, is_control):
    if multiple_phases:
        return "synchronize"
    if is_control:
        return "control_transfer"
    return "collective" if operation in _HOST_COLLECTIVES else "transfer"


def _record(
    executor,
    block,
    layer_id,
    step,
    submission,
    query,
    estimate,
    predecessors,
    resource_ids,
    *,
    ready_at,
    start_at,
    end_at,
    multiple_phases,
    is_control,
):
    wire_node_id = submission.wire_node_id
    executor.trace.record(
        RankTraceEvent(
            iteration_id=block.iteration_id,
            block_id=block.block_id,
            layer_id=layer_id,
            phase=block.phase,
            event_type=_event_type(
                step.operation, multiple_phases=multiple_phases, is_control=is_control
            ),
            operation=step.operation,
            direction=step.direction,
            resource_id=(
                f"completion:{wire_node_id}"
                if multiple_phases or not resource_ids
                else resource_ids[0]
            ),
            resource_ids=() if multiple_phases else resource_ids,
            ready_at=end_at if multiple_phases else ready_at,
            start_at=end_at if multiple_phases else start_at,
            end_at=end_at,
            queue_duration=0.0 if multiple_phases else start_at - ready_at,
            service_duration=0.0 if multiple_phases else end_at - start_at,
            request_count=block.request_count,
            token_count=block.token_count,
            source_id=estimate.source_id,
            dataset_version=estimate.dataset_version,
            match_type=estimate.match_type,
            payload_bytes=step.payload_bytes,
            details={
                **estimate.details,
                "communication_operation": step.operation,
                "phase_completion_only": multiple_phases,
                "message_class": "control" if is_control else "data",
                "transport_backend": query.transport_backend,
                "wire_dtype": query.dtype,
                **(
                    {
                        "control_schema": step.metadata["control_schema"],
                        "payload_utf8": step.metadata.get("payload_utf8"),
                    }
                    if is_control
                    else {}
                ),
                "execution_protocol": executor.cluster_config.af.execution_protocol,
                "readiness_mode": submission.readiness_mode,
                "readiness_wait_started_at": submission.wait_started_at,
                "peer_ready_at": submission.peer_ready_at,
                "readiness_wait_duration": submission.peer_ready_at
                - submission.wait_started_at,
                **(
                    {
                        "communication_ready_at": submission.ready_at,
                        "host_submit_finished_at": submission.submitted_at,
                        "communication_timing_mode": "separated",
                    }
                    if executor.cluster_config.af.communication_timing.enabled
                    else {}
                ),
            },
            source_domain=step.source_domain,
            target_domain=step.target_domain,
            logical_participants=step.logical_participants,
            participant_ranks=step.domain_ranks,
            physical_endpoints=step.physical_workers,
            node_id=wire_node_id,
            predecessor_ids=predecessors,
            dp_rank=step.dp_rank,
            tp_rank=step.tp_rank,
            ep_rank=step.ep_rank,
            tp_group=step.tp_group,
            ep_group=step.ep_group,
            logical_stage_id=step.logical_stage_id,
            layer_type=step.layer_type,
            tensor_slices=step.tensor_slices,
            source_endpoint=step.source_endpoint,
            target_endpoint=step.target_endpoint,
            source_layout=step.source_layout,
            target_layout=step.target_layout,
            routing_edges=step.routing_edges,
        )
    )


def _finish(executor, block, layer_id, step, submission, end_at, *, is_control):
    is_collective = step.operation in _HOST_COLLECTIVES
    wire_node_id = submission.wire_node_id
    communication_ready_at = submission.ready_at
    submission_finished_at = submission.submitted_at
    completers = (
        step.physical_workers if is_collective else (step.physical_workers[-1],)
    )
    yield from services.run_communication_host_stage(
        executor,
        block,
        layer_id,
        step,
        step.node_id,
        (wire_node_id,),
        completers,
        (
            0.0
            if is_control
            else services.host_cost_us(executor, "host_completion_us", block) / 1e6
        ),
        "synchronize",
        details=(
            {
                "cost_field": None if is_control else "host_completion_us",
                "communication_ready_at": communication_ready_at,
                "submission_finished_at": submission_finished_at,
                "transfer_finished_at": end_at,
                "dependency_wait_duration": end_at - submission_finished_at,
                "wait_is_dependency_not_additional_service": True,
            }
            if executor.trace.enabled
            else None
        ),
    )
