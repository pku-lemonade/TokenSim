"""Router placement and metadata dependencies in a mixture-of-experts layer."""

from dataclasses import replace

from TokenSim.deployment.planning.nodes import ExecutionNode
from TokenSim.errors import ConfigurationError


def plan_router(planner, ctx, nodes):
    a_leader = min(ctx.a_bindings, key=lambda item: item.tp_rank)
    # ``ctx.attention_ids`` is the post-attention norm frontier in the MLA
    # runtime.  Using the collective directly here would leave those norm
    # nodes as orphan terminals when TP>1.
    a_ready = tuple(ctx.attention_ids.values())
    routing_edges = tuple(
        planner._routing_edge(assignment) for assignment in ctx.snapshot.assignments
    )
    router_id = f"{ctx.prefix}:router"
    router_on_f = planner.cluster_config.af.router_location == "f"
    if router_on_f and ctx.f_domain.parallel.data_parallel_size != 1:
        raise ConfigurationError("F-side leader Router requires one F DP replica")
    if (
        not router_on_f
        and planner.cluster_config.af.transport_router_logits
        and (len(ctx.a_bindings) != 1 or len(ctx.f_service_bindings) != 1)
    ):
        raise ConfigurationError(
            "Transporting A-side Router logits requires one A rank and one F service rank"
        )
    router_binding = ctx.f_service_bindings[0] if router_on_f else a_leader
    router_node = planner._runtime_compute_node(
        node_id=router_id,
        operation="router_topk",
        stage="router",
        predecessors=a_ready,
        binding=router_binding,
        layer_type="moe",
        layer_id=ctx.layer_id,
        token_count=len(ctx.tokens),
        original_token_count=len(ctx.tokens),
        assignment_count=len(ctx.snapshot.assignments),
        output_token_count=len(ctx.tokens),
        expert_ids=tuple(expert for expert, _ in ctx.snapshot.expert_histogram),
        shape={
            "tokens": len(ctx.tokens),
            "hidden_size": planner.hidden_size,
            "num_experts": ctx.layer.num_experts,
            "top_k": ctx.layer.top_k,
        },
        routing_edges=routing_edges,
    )
    if not router_on_f:
        nodes.append(router_node)
    return router_node, router_binding, router_on_f, a_leader


def route_on_ffn(
    planner, ctx, nodes, router_node, router_binding, arrivals, specs, *, multi_rank
):
    router_id = router_node.node_id
    combine_routing_ready = {}
    leader_arrivals = (
        arrivals[f"{ctx.prefix}:f_input:r{router_binding.domain_rank}"]
        if multi_rank
        else tuple(
            dict.fromkeys(
                pred for predecessors in arrivals.values() for pred in predecessors
            )
        )
    )
    router_node = replace(router_node, predecessor_ids=leader_arrivals)
    nodes.append(router_node)
    routing_ready = {router_binding.domain_rank: router_id}
    # A-side weighted Combine also needs the selected IDs/weights.
    for binding in (*ctx.f_service_bindings, *ctx.a_bindings):
        if (
            binding.domain == ctx.f_domain.name
            and binding.domain_rank == router_binding.domain_rank
        ):
            continue
        node_id = (
            f"{ctx.prefix}:routing_metadata:{binding.domain}:r{binding.domain_rank}"
        )
        source = planner._endpoint(router_binding)
        target = planner._endpoint(binding)
        nodes.append(
            ExecutionNode(
                node_id=node_id,
                operation="af_router_metadata",
                kind="communication",
                predecessor_ids=(router_id,),
                stage=None,
                direction=(
                    "f_to_f" if binding.domain == ctx.f_domain.name else "f_to_a"
                ),
                source_domain=ctx.f_domain.name,
                target_domain=binding.domain,
                logical_participants=(
                    router_binding.instance,
                    binding.instance,
                ),
                domain_ranks=(router_binding.domain_rank, binding.domain_rank),
                physical_workers=(
                    router_binding.physical_identity,
                    binding.physical_identity,
                ),
                dp_rank=binding.dp_rank,
                network=ctx.link.network,
                resource_group=ctx.link.resource_group,
                resource_lane="shared" if ctx.link.duplex == "half" else "f_to_a",
                # Explicit protocol: int32 expert IDs + float32 weights.
                payload_bytes=len(ctx.tokens) * ctx.layer.top_k * 8,
                layer_type="moe",
                logical_stage_id=f"{ctx.prefix}:routing_metadata",
                leg_id=node_id,
                source_endpoint=source,
                target_endpoint=target,
                participant_endpoints=(source, target),
                metadata={
                    "original_token_count": len(ctx.tokens),
                    "assignment_count": len(ctx.snapshot.assignments),
                },
            )
        )
        if binding.domain == ctx.f_domain.name:
            routing_ready[binding.domain_rank] = node_id
        else:
            combine_routing_ready[binding.domain_rank] = node_id
    if multi_rank:
        arrivals = {
            consumer: tuple(
                dict.fromkeys(
                    (
                        *arrivals[f"{ctx.prefix}:f_input:r{binding.domain_rank}"],
                        routing_ready[binding.domain_rank],
                    )
                )
            )
            for binding, consumer, _ in specs
        }
    else:
        arrivals = {
            name: tuple(dict.fromkeys((*preds, router_id)))
            for name, preds in arrivals.items()
        }
    return arrivals, combine_routing_ready
