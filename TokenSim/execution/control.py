"""Native control serialization, call ordering and receiver readiness."""

from dataclasses import replace
import json

import simpy

from TokenSim.execution import communication as run_communication
from TokenSim.execution import services as run_services
from TokenSim.deployment.planning.nodes import ExecutionNode
from TokenSim.latency.rank.queries import ServiceEstimate
from TokenSim.trace.rank_metrics import RankTraceEvent


def encode_eager_control(token_count):
    """Match the reviewed AFD compact, sorted JSON schema for one eager stage."""
    if type(token_count) is not int or token_count <= 0:
        raise ValueError("native control token count must be a positive integer")
    payload = {
        "dp_metadata_list": {
            "0": {
                "num_tokens_across_dp_cpu": [token_count],
                "max_tokens_across_dp_cpu": token_count,
            }
        },
        "is_graph_capturing": False,
        "is_warmup": False,
        "is_graph_replaying": False,
        "is_profile": False,
    }
    return json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")


def control_nodes(executor, block):
    link = executor._links[block.link_name]
    a = executor.runtime_plan.bindings_for_instance(
        block.placement.a_domain, block.placement.a_instance
    )[0]
    f = executor.runtime_plan.bindings_for_instance(
        block.placement.f_domain, block.placement.f_instance
    )[0]
    prefix = f"i{block.iteration_id}:control"
    payload = encode_eager_control(block.token_count)
    nodes = []
    for name, size, dtype in (
        ("length", 8, "int64"),
        ("payload", len(payload), "uint8"),
    ):
        nodes.append(
            ExecutionNode(
                node_id=f"{prefix}:{name}",
                operation=f"af_control_{name}",
                kind="communication",
                predecessor_ids=(),
                stage=None,
                direction="a_to_f",
                source_domain=a.domain,
                target_domain=f.domain,
                logical_participants=(
                    f"{a.domain}:r{a.domain_rank}",
                    f"{f.domain}:r{f.domain_rank}",
                ),
                domain_ranks=(a.domain_rank, f.domain_rank),
                physical_workers=(a.physical_identity, f.physical_identity),
                dp_rank=0,
                network=link.network,
                resource_group=link.resource_group,
                payload_bytes=size,
                metadata={
                    "message_class": "control",
                    "wire_dtype": dtype,
                    "transport_backend": "torch_distributed_nccl",
                    "control_schema": "afd-eager-dp1-v1",
                    "payload_utf8": payload.decode() if name == "payload" else None,
                },
            )
        )
    return tuple(nodes)


def control_stage(
    executor,
    block,
    template,
    name,
    predecessors,
    identity,
    duration,
    *,
    device=False,
    node_id=None,
):
    node_id = node_id or f"i{block.iteration_id}:control:{name}"
    stage = replace(template, operation=name)
    profile = executor.operation_profile
    if device and profile is not None and name in profile.document["operations"]:
        entry = profile.document["operations"][name]
        keyed = executor.resources.host_resources_for((identity,))
        estimate = ServiceEstimate(
            entry["fixed_us"] / 1e6,
            f"operation-profile:{profile.fingerprint}:{name}",
            details={
                "timing_scope": "operation_service",
                "coverage": entry["coverage"],
                "resource_model": entry["resource_model"],
                "input_ready": entry["input_ready"],
                "completion": entry["completion"],
                "effective_cost_us": entry["fixed_us"],
                "calibrated": profile.document["evidence"]["kind"] == "measured",
                "profile_id": profile.document["profile_id"],
                "limitation": "calling thread approximation; independent copy engine contention unmodeled",
            },
        )
        ready, start, end, _ = yield from run_services.run_resources_stage(
            executor, block, -1, node_id, tuple(r for _, r in keyed), lambda: estimate
        )
        if executor.trace.enabled:
            executor.trace.record(
                RankTraceEvent(
                    iteration_id=block.iteration_id,
                    block_id=block.block_id,
                    layer_id=-1,
                    phase=block.phase,
                    event_type="operation_service",
                    operation=name,
                    resource_id=keyed[0][0],
                    resource_ids=tuple(k for k, _ in keyed),
                    ready_at=ready,
                    start_at=start,
                    end_at=end,
                    queue_duration=start - ready,
                    service_duration=end - start,
                    request_count=block.request_count,
                    token_count=block.token_count,
                    source_id=estimate.source_id,
                    details={
                        **estimate.details,
                        "message_class": (
                            "engine_output"
                            if name == "sampled_token_readback"
                            else (
                                "engine_prepare" if name.startswith("a_") else "control"
                            )
                        ),
                    },
                    node_id=node_id,
                    predecessor_ids=predecessors,
                    physical_endpoints=(identity,),
                )
            )
        executor.active_stages.pop((block.iteration_id, block.block_id, node_id), None)
    elif not device:
        yield from run_services.run_communication_host_stage(
            executor,
            block,
            -1,
            stage,
            node_id,
            predecessors,
            (identity,),
            duration / 1e6,
            "host_prepare",
            details={
                "message_class": "control",
                "cost_scope": name,
                "cost_field": f"control_{name}_us",
                "calibrated": False,
            },
        )
    else:
        keyed = executor.resources.compute_resources_for((identity,))
        estimate = ServiceEstimate(
            duration / 1e6,
            "assumption:control-device-service",
            details={
                "timing_scope": "device_service",
                "cost_scope": name,
                "calibrated": False,
            },
        )
        ready, start, end, _ = yield from run_services.run_resources_stage(
            executor, block, -1, node_id, tuple(r for _, r in keyed), lambda: estimate
        )
        if executor.trace.enabled:
            executor.trace.record(
                RankTraceEvent(
                    iteration_id=block.iteration_id,
                    block_id=block.block_id,
                    layer_id=-1,
                    phase=block.phase,
                    event_type="control_device",
                    operation=name,
                    resource_id=f"worker:{keyed[0][0]}",
                    resource_ids=tuple(f"worker:{key}" for key, _ in keyed),
                    ready_at=ready,
                    start_at=start,
                    end_at=end,
                    queue_duration=start - ready,
                    service_duration=end - start,
                    request_count=block.request_count,
                    token_count=block.token_count,
                    source_id=estimate.source_id,
                    details={**estimate.details, "message_class": "control"},
                    node_id=node_id,
                    predecessor_ids=predecessors,
                    physical_endpoints=(identity,),
                )
            )
        executor.active_stages.pop((block.iteration_id, block.block_id, node_id), None)
    return node_id


def run_native_control(executor, block, state):
    if executor.cluster_config.af.communication_timing.native_call_order_enabled:
        yield from run_native_order_control(executor, block, state)
        return
    timing = executor.cluster_config.af.communication_timing
    length, payload = control_nodes(executor, block)
    a, f = length.physical_workers
    prepared = yield from run_services.wait_step_preparation(executor, block, (a,))
    encoded = yield from control_stage(
        executor,
        block,
        length,
        "encode",
        prepared,
        a,
        run_services.host_cost_us(executor, "control_encode_us", block),
    )
    staged = yield from control_stage(
        executor,
        block,
        length,
        "h2d",
        (encoded,),
        a,
        timing.control_h2d_us,
        device=True,
    )
    link = executor._links[block.link_name]
    yield from run_communication.run_planned_communication(
        executor, block, -1, link, replace(length, predecessor_ids=(staged,))
    )
    read_size = yield from control_stage(
        executor,
        block,
        length,
        "length_readback",
        (length.node_id,),
        f,
        timing.control_length_readback_us,
        device=True,
    )
    # The receiving allocation depends on the CPU-visible length. The
    # aggregate delivery model starts payload transport only after this.
    yield from run_communication.run_planned_communication(
        executor,
        block,
        -1,
        link,
        replace(payload, predecessor_ids=(read_size,)),
        transport_completed=state["a_ready"],
    )
    copied = yield from control_stage(
        executor,
        block,
        payload,
        "payload_readback",
        (payload.node_id,),
        f,
        timing.control_payload_readback_us,
        device=True,
    )
    decoded = yield from control_stage(
        executor,
        block,
        payload,
        "decode",
        (copied,),
        f,
        run_services.host_cost_us(executor, "control_decode_us", block),
    )
    if (
        executor.operation_profile is not None
        and "f_dp_metadata" in executor.operation_profile.document["operations"]
    ):
        state["f_node"] = yield from control_stage(
            executor, block, payload, "f_dp_metadata", (decoded,), f, 0, device=True
        )
    state["f_ready"].succeed()


def native_control_message(executor, *args, **kwargs):
    try:
        yield from run_communication.run_planned_communication(
            executor, *args, **kwargs
        )
    except simpy.Interrupt:
        return
    except Exception as exc:
        return exc


def start_native_call_order(executor, block, state):
    state["calls"] = {}
    state["length_cpu_ready"] = executor.env.event()
    state["a_device_ready"] = executor.env.event()
    state["a_node"] = f"i{block.iteration_id}:control:payload:host_submit"
    length, payload = control_nodes(executor, block)
    entries = [(length, -1, ()), (payload, -1, ("length_cpu_ready",))]
    previous_return = None
    link = executor._links[block.link_name]
    for layer in range(executor.total_layers):
        nodes = executor.plan_builder.build_layer(block, layer, link).nodes
        outbound = next(
            n for n in nodes if n.kind == "communication" and n.direction == "a_to_f"
        )
        inbound = next(
            n for n in nodes if n.kind == "communication" and n.direction == "f_to_a"
        )
        entries.extend(
            [
                (outbound, layer, (previous_return,) if previous_return else ()),
                (inbound, layer, (outbound.node_id,)),
            ]
        )
        previous_return = inbound.node_id
    for node, _, _ in entries:
        state["calls"][node.node_id] = {"submitted": executor.env.event()}
    for node, layer, dependencies in entries:
        state["calls"][node.node_id]["receiver"] = executor.env.process(
            native_receive_call(executor, block, layer, node, state, dependencies)
        )


def native_receive_call(executor, block, layer, node, state, dependencies):
    try:
        predecessors = []
        for dependency in dependencies:
            if dependency == "length_cpu_ready":
                yield state[dependency]
                predecessors.append(f"i{block.iteration_id}:control:length_readback")
            else:
                yield state["calls"][dependency]["submitted"]
                predecessors.append(dependency + ":host_submit")
        field = run_services.native_call_cost_field(executor, node, "receive")
        yield from run_services.run_receiver_submit(
            executor,
            block,
            layer,
            replace(node, predecessor_ids=tuple(predecessors)),
            node.node_id + ":receive_submit",
            run_services.host_cost_us(executor, field, block) / 1e6,
            field,
        )
    except simpy.Interrupt:
        return
    except Exception as exc:
        # The communication owner rethrows this under its normal DAG guard.
        return exc


def run_native_order_control(executor, block, state):
    timing = executor.cluster_config.af.communication_timing
    length, payload = control_nodes(executor, block)
    a, f = length.physical_workers
    prepared = yield from run_services.wait_step_preparation(executor, block, (a,))
    encoded = yield from control_stage(
        executor,
        block,
        length,
        "encode",
        prepared,
        a,
        run_services.host_cost_us(executor, "control_encode_us", block),
    )
    staged = yield from control_stage(
        executor,
        block,
        length,
        "h2d",
        (encoded,),
        a,
        timing.control_h2d_us,
        device=True,
    )
    link = executor._links[block.link_name]
    children = []
    try:
        length_process = executor.env.process(
            native_control_message(
                executor, block, -1, link, replace(length, predecessor_ids=(staged,))
            )
        )
        children.append(length_process)
        yield executor.env.any_of(
            (state["calls"][length.node_id]["submitted"], length_process)
        )
        if length_process.triggered and isinstance(length_process.value, Exception):
            raise length_process.value
        payload_process = executor.env.process(
            native_control_message(
                executor,
                block,
                -1,
                link,
                replace(payload, predecessor_ids=(length.node_id + ":host_submit",)),
                transport_completed=state["a_device_ready"],
            )
        )
        children.append(payload_process)
        result = yield length_process
        if isinstance(result, Exception):
            raise result
        yield from control_stage(
            executor,
            block,
            length,
            "length_readback",
            (length.node_id,),
            f,
            timing.control_length_readback_us,
            device=True,
        )
        state["length_cpu_ready"].succeed()
        result = yield payload_process
        if isinstance(result, Exception):
            raise result
        copied = yield from control_stage(
            executor,
            block,
            payload,
            "payload_readback",
            (payload.node_id,),
            f,
            timing.control_payload_readback_us,
            device=True,
        )
        decoded = yield from control_stage(
            executor,
            block,
            payload,
            "decode",
            (copied,),
            f,
            run_services.host_cost_us(executor, "control_decode_us", block),
        )
        if (
            executor.operation_profile is not None
            and "f_dp_metadata" in executor.operation_profile.document["operations"]
        ):
            state["f_node"] = yield from control_stage(
                executor, block, payload, "f_dp_metadata", (decoded,), f, 0, device=True
            )
        state["f_ready"].succeed()
    finally:
        for child in children:
            if child.is_alive:
                child.interrupt("native control cancelled")
        if children:
            yield executor.env.all_of(children)
