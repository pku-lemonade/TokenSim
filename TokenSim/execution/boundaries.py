"""Embedding, output and sampling dependencies around repeated model layers."""

from dataclasses import replace

from . import control as protocol
from .dependencies import run_dag
from . import pipeline
from . import services
from TokenSim.deployment.planning.dependencies import OperationGroup
from TokenSim.deployment.planning.nodes import ExecutionNode, RankLocalWork
from TokenSim.latency.rank.queries import RankEndpoint
from TokenSim.dtypes import dtype_size_bytes
from TokenSim.errors import ConfigurationError


def validate_boundaries(executor):
    model = executor.model
    if executor.runtime_plan is None:
        raise ConfigurationError("whole-model AF execution requires a runtime plan")
    if (
        executor.overhead_profile is not None
        and any(
            name in executor.overhead_profile.document["costs"]
            for name in ("engine_output_process_us", "engine_runner_bookkeeping_us")
        )
        and (
            executor.operation_profile is None
            or "sampled_token_readback"
            not in executor.operation_profile.document["operations"]
        )
    ):
        raise ConfigurationError(
            "engine output processing requires sampled_token_readback completion"
        )
    for domain in executor.runtime_plan.domains:
        if (
            domain.capability == "af_attention"
            and model.vocab_size % domain.tensor_parallel_size
        ):
            raise ConfigurationError("vocab_size must divide the attention TP size")


def _logits_rows(block):
    if block.logits_rows is not None:
        return block.logits_rows
    return block.token_count


def _boundary_nodes(executor, block, operation):
    layer = 0 if operation == "embedding_lookup" else executor.total_layers - 1
    bindings = executor.runtime_plan.bindings_for_layer(
        block.placement.a_domain, block.placement.a_instance, layer
    )
    tp = len(bindings)
    tokens = (
        _logits_rows(block)
        if operation in {"lm_head", "token_selection"}
        else block.token_count
    )
    if tokens == 0:
        return ()
    shape = (
        ("tokens", tokens),
        ("hidden_size", executor.hidden_size),
        ("global_hidden_size", executor.hidden_size),
        ("tp_size", tp),
    )
    return tuple(
        ExecutionNode(
            node_id=f"i{block.iteration_id}:b{block.block_id}:boundary:{operation}:r{binding.domain_rank}",
            operation=operation,
            kind="compute",
            predecessor_ids=(),
            stage="layout",
            direction=None,
            source_domain=binding.domain,
            target_domain=binding.domain,
            logical_participants=(f"{binding.domain}:r{binding.domain_rank}",),
            domain_ranks=(binding.domain_rank,),
            physical_workers=(binding.physical_identity,),
            dp_rank=binding.dp_rank,
            tp_rank=binding.tp_rank,
            ep_rank=binding.ep_rank,
            tp_group=binding.tp_group,
            ep_group=binding.ep_group,
            local_work=RankLocalWork(token_count=tokens, tensor_shape=shape),
        )
        for binding in bindings
    )


def _boundary_collective(executor, block, name, operation, after_stage, payload):
    layer = 0 if name == "embedding_reduce" else executor.total_layers - 1
    bindings = executor.runtime_plan.bindings_for_layer(
        block.placement.a_domain, block.placement.a_instance, layer
    )
    if len(bindings) <= 1:
        return None
    ranks = tuple(binding.domain_rank for binding in bindings)
    candidates = [
        plan
        for plan in executor.runtime_plan.collective_plans
        if plan.domain == block.placement.a_domain
        and plan.operation == operation
        and plan.after_stage == after_stage
        and set(plan.participant_ranks) == set(ranks)
    ]
    if len(candidates) != 1:
        raise ConfigurationError(
            f"boundary {name} requires one {operation} plan for ranks={ranks}"
        )
    plan = candidates[0]
    endpoints = tuple(
        RankEndpoint(
            binding.domain,
            binding.domain_rank,
            binding.physical_identity,
            binding.hardware,
            binding.dp_rank,
            binding.tp_rank,
            binding.ep_rank,
        )
        for binding in bindings
    )
    return OperationGroup(
        (
            ExecutionNode(
                node_id=f"i{block.iteration_id}:b{block.block_id}:boundary:{name}",
                operation=operation,
                kind="communication",
                predecessor_ids=(),
                stage=None,
                direction="collective",
                source_domain=plan.domain,
                target_domain=plan.domain,
                logical_participants=tuple(f"{plan.domain}:r{rank}" for rank in ranks),
                domain_ranks=ranks,
                physical_workers=tuple(b.physical_identity for b in bindings),
                dp_rank=bindings[0].dp_rank,
                network=plan.network,
                resource_group=plan.resource_group,
                resource_lane=plan.resource_lane,
                payload_bytes=payload,
                metadata=(
                    {"collective_algorithm": plan.algorithm}
                    if plan.algorithm != "ring"
                    else {}
                ),
                participant_endpoints=endpoints,
                logical_input_bytes_per_rank=tuple((rank, payload) for rank in ranks),
            ),
        )
    )


def _run_model_dag(executor, block, layer, link, dag, previous):
    if executor.model is None:
        yield from run_dag(executor, block, layer, link, dag)
        return ()
    indices = executor.trace.iteration_event_indices
    offset = len(indices.get(block.iteration_id, ())) if executor.trace.enabled else 0
    yield from run_dag(executor, block, layer, link, dag)
    if executor.trace.enabled and previous:
        # Only this DAG's newly emitted roots; unrelated blocks may interleave.
        for index in indices.get(block.iteration_id, ())[offset:]:
            event = executor.trace.events[index]
            if (
                event.iteration_id == block.iteration_id
                and event.block_id == block.block_id
                and event.event_type != "host_prepare"
                and (
                    not event.predecessor_ids
                    or all(
                        p.startswith(f"i{block.iteration_id}:prepare:")
                        or p == f"i{block.iteration_id}:control:payload:transport"
                        or p == f"i{block.iteration_id}:control:payload:host_submit"
                        for p in event.predecessor_ids
                    )
                )
            ):
                executor.trace.events[index] = replace(
                    event,
                    predecessor_ids=tuple(
                        dict.fromkeys((*previous, *event.predecessor_ids))
                    ),
                )
    return dag.terminal_node_ids


def _embedding(executor, block, link):
    previous = ()
    bytes_per_element = dtype_size_bytes(executor.dtype, role="activation_dtype")
    previous = yield from _run_model_dag(
        executor,
        block,
        -1,
        link,
        OperationGroup(_boundary_nodes(executor, block, "embedding_lookup")),
        previous,
    )
    dag = _boundary_collective(
        executor,
        block,
        "embedding_reduce",
        "all_reduce",
        "a_compute",
        block.token_count * executor.hidden_size * bytes_per_element,
    )
    if dag is not None:
        previous = yield from _run_model_dag(executor, block, -1, link, dag, previous)
    return previous


def run_block(executor, block):
    """Apply the same layer schedule with or without model boundary costs."""
    link = executor._links[block.link_name]
    previous = ()
    if executor.model is not None:
        previous = yield from _embedding(executor, block, link)
    for layer in range(executor.total_layers):
        if executor.model is not None:
            previous = yield from executor.layer_barrier.wait(block, layer, previous)
        handoff = pipeline.pipeline_handoff(executor, block, layer)
        if handoff is not None:
            previous = yield from _run_model_dag(
                executor, block, layer, link, handoff, previous
            )
        dag = executor.plan_builder.build_layer(block, layer, link)
        executor.transport_effects.register_layer(block, layer, dag)
        previous = yield from _run_model_dag(
            executor, block, layer, link, dag, previous
        )
        executor.transport_effects.release_layer(block, layer)
    if executor.model is not None:
        yield from _output(executor, block, link, previous)
    iteration = executor.active_iterations[block.iteration_id]
    iteration.block_completed_at[block.block_id] = executor.env.now


def _output(executor, block, link, previous):
    bytes_per_element = dtype_size_bytes(executor.dtype, role="activation_dtype")
    bindings = executor.runtime_plan.bindings_for_layer(
        block.placement.a_domain, block.placement.a_instance, executor.total_layers - 1
    )
    for operation in ("final_norm", "lm_head"):
        nodes = _boundary_nodes(executor, block, operation)
        if nodes:
            previous = yield from _run_model_dag(
                executor, block, -1, link, OperationGroup(nodes), previous
            )
    tokens = _logits_rows(block)
    if tokens:
        dag = _boundary_collective(
            executor,
            block,
            "logits_gather",
            "all_gather",
            "residual",
            tokens * (executor.model.vocab_size // len(bindings)) * bytes_per_element,
        )
        if dag is not None:
            previous = yield from _run_model_dag(
                executor, block, -1, link, dag, previous
            )
        previous = yield from _run_model_dag(
            executor,
            block,
            -1,
            link,
            OperationGroup(_boundary_nodes(executor, block, "token_selection")),
            previous,
        )
    output_anchor = (
        _boundary_nodes(executor, block, "token_selection")
        or _boundary_nodes(
            executor, replace(block, logits_rows=block.request_count), "final_norm"
        )
    )[0]
    if (
        tokens > 0
        and executor.operation_profile is not None
        and "sampled_token_readback"
        in executor.operation_profile.document["operations"]
    ):
        # The native supported path is 1A1F, single in-flight decode.
        # Sampling's device completion is a predecessor, never fitted into
        # the ready-input readback constant. Iteration completion follows it.
        identity = bindings[0].physical_identity
        output = yield from protocol.control_stage(
            executor,
            block,
            output_anchor,
            "sampled_token_readback",
            previous,
            identity,
            0,
            device=True,
            node_id=f"i{block.iteration_id}:output:sampled_token_readback",
        )
        previous = (output,)
    bookkeeping_cost = services.host_cost_us(
        executor, "engine_runner_bookkeeping_us", block
    )
    if bookkeeping_cost:
        node_id = f"i{block.iteration_id}:output:bookkeeping"
        yield from services.run_communication_host_stage(
            executor,
            block,
            -1,
            output_anchor,
            node_id,
            previous,
            (bindings[0].physical_identity,),
            bookkeeping_cost / 1e6,
            "host_prepare",
            details={
                "cost_field": "engine_runner_bookkeeping_us",
                "cost_scope": "per_step_per_worker",
            },
        )
        previous = (node_id,)
    output_cost = services.host_cost_us(executor, "engine_output_process_us", block)
    if output_cost:
        yield from services.run_communication_host_stage(
            executor,
            block,
            -1,
            output_anchor,
            f"i{block.iteration_id}:output:process",
            previous,
            (bindings[0].physical_identity,),
            output_cost / 1e6,
            "host_prepare",
            details={
                "cost_field": "engine_output_process_us",
                "cost_scope": "per_step_per_worker",
            },
        )
