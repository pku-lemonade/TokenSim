"""Plan routing, activation transfers, expert execution and weighted combination."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from TokenSim.config.protocol.domains import ExecutionDomainConfig
from TokenSim.config.protocol.links import AFLinkConfig
from TokenSim.deployment.layout.records import LayerLayout, RankBinding
from TokenSim.deployment.planning.batching import Microbatch
from TokenSim.deployment.planning.compute import group_routed_expert_nodes
from TokenSim.deployment.planning.dependencies import OperationGroup
from TokenSim.deployment.planning.nodes import ExecutionNode, _TransferCopy
from TokenSim.latency.rank.queries import RoutingEdge
from TokenSim.moe.routing_models import LayerRoutingSnapshot

from .moe_routing import plan_router, route_on_ffn


@dataclass(frozen=True, slots=True, kw_only=True)
class MoELayer:
    block: Microbatch
    layer_id: int
    layer: LayerLayout
    snapshot: LayerRoutingSnapshot
    link: AFLinkConfig
    prefix: str
    a_domain: ExecutionDomainConfig
    f_domain: ExecutionDomainConfig
    a_bindings: tuple[RankBinding, ...]
    f_service_bindings: tuple[RankBinding, ...]
    attention_ids: Mapping[int, str]
    a_collective: ExecutionNode | None

    @property
    def tokens(self) -> tuple[tuple[int, int], ...]:
        return self.snapshot.original_tokens

    def build(self, planner, nodes: list[ExecutionNode]) -> OperationGroup:
        if planner.cluster_config.af.execution_protocol == "vllm_afd":
            return planner._build_native_moe_tail(
                layer_id=self.layer_id,
                layer=self.layer,
                snapshot=self.snapshot,
                link=self.link,
                prefix=self.prefix,
                nodes=nodes,
                a_bindings=self.a_bindings,
                f_bindings=self.f_service_bindings,
                attention_ids=self.attention_ids,
                a_collective=self.a_collective,
            )

        router, binding, on_ffn, leader = plan_router(planner, self, nodes)
        experts = _expert_targets(planner, self)
        arrivals, multi_rank = _transfer_inputs(
            planner,
            self,
            nodes,
            experts,
            router.node_id,
            leader,
            on_ffn=on_ffn,
        )
        combine_ready = {}
        if on_ffn:
            arrivals, combine_ready = route_on_ffn(
                planner,
                self,
                nodes,
                router,
                binding,
                arrivals,
                experts.specs,
                multi_rank=multi_rank,
            )
        combine_ids = {
            rank.domain_rank: f"{self.prefix}:combine:r{rank.domain_rank}"
            for rank in self.a_bindings
        }
        dtype = planner.runtime_plan.dtypes_for_link(self.link.name).f_to_a_dtype
        routed = _routed_outputs(
            planner, self, nodes, experts, arrivals, combine_ids, dtype
        )
        shared = _shared_outputs(
            planner, self, nodes, experts, arrivals, combine_ids, dtype
        )
        _combine(
            planner,
            self,
            nodes,
            tuple(routed + shared),
            combine_ids,
            combine_ready,
            router.routing_edges,
            has_shared=bool(experts.shared_bindings),
        )
        if planner.cluster_config.af.routed_expert_execution == "grouped":
            nodes = list(group_routed_expert_nodes(tuple(nodes)))
        return OperationGroup(tuple(nodes))


@dataclass(frozen=True, slots=True)
class _ExpertTargets:
    specs: tuple
    edges_by_consumer: dict
    routed: tuple
    shared_bindings: tuple
    shared_ids: dict


def _expert_targets(planner, ctx):
    assignments_by_expert: dict[int, list[Any]] = {}
    for assignment in ctx.snapshot.assignments:
        assignments_by_expert.setdefault(assignment.expert_id, []).append(assignment)
    routed_specs: list[tuple[Any, str, tuple[tuple[int, int], ...]]] = []
    routed_edges_by_consumer: dict[str, tuple[RoutingEdge, ...]] = {}
    routed_nodes = []
    for expert_id, assignments in sorted(assignments_by_expert.items()):
        bindings = planner.runtime_plan.expert_execution(
            ctx.f_domain.name,
            expert_id,
            ctx.block.placement.f_dp_rank,
            ctx.layer_id,
        )
        ids = {
            binding.domain_rank: (
                f"{ctx.prefix}:routed:e{expert_id}:r{binding.domain_rank}"
            )
            for binding in bindings
        }
        expert_tokens = tuple(
            (assignment.request_id, assignment.token_id) for assignment in assignments
        )
        for binding in bindings:
            routed_specs.append((binding, ids[binding.domain_rank], expert_tokens))
            routed_edges_by_consumer[ids[binding.domain_rank]] = tuple(
                planner._routing_edge(assignment) for assignment in assignments
            )
        routed_nodes.append((expert_id, bindings, ids, tuple(assignments)))

    shared_ids: dict[int, str] = {}
    shared_specs: list[tuple[Any, str, tuple[tuple[int, int], ...]]] = []
    if ctx.layer.num_shared_experts > 0:
        shared_bindings = planner.runtime_plan.component_execution(
            ctx.f_domain.name,
            ctx.layer_id,
            "shared_expert",
            ctx.block.placement.f_dp_rank,
        )
        shared_ids = {
            binding.domain_rank: f"{ctx.prefix}:shared:r{binding.domain_rank}"
            for binding in shared_bindings
        }
        shared_specs.extend(
            (binding, shared_ids[binding.domain_rank], ctx.tokens)
            for binding in shared_bindings
        )
    else:
        shared_bindings = ()
    return _ExpertTargets(
        tuple(routed_specs + shared_specs),
        routed_edges_by_consumer,
        tuple(routed_nodes),
        shared_bindings,
        shared_ids,
    )


def _transfer_inputs(planner, ctx, nodes, experts, router_id, a_leader, *, on_ffn):
    # With an F-side leader Router, every F rank receives the full block
    # independently of the sampled routing. Selecting remote destinations
    # before the Router finishes would grant the scheduler free lookahead.
    multi_f_router = on_ffn and (
        len(ctx.f_service_bindings) > 1 or len(ctx.a_bindings) > 1
    )
    activation_specs = (
        tuple(
            (binding, f"{ctx.prefix}:f_input:r{binding.domain_rank}", ctx.tokens)
            for binding in ctx.f_service_bindings
        )
        if multi_f_router
        else experts.specs
    )
    a_to_f_copies = planner._activation_copies(
        tokens=ctx.tokens,
        a_bindings=ctx.a_bindings,
        target_specs=activation_specs,
        producer_ids=ctx.attention_ids,
        collective=ctx.a_collective,
        barrier_predecessor=None if on_ffn else router_id,
        transfer_dtype=planner.runtime_plan.dtypes_for_link(ctx.link.name).a_to_f_dtype,
        routing_edges_by_consumer=(
            None if multi_f_router else experts.edges_by_consumer
        ),
    )
    arrivals = planner._append_transfer_stage(
        nodes,
        logical_stage_id=f"{ctx.prefix}:a_to_f",
        operation="af_a_to_f",
        direction="a_to_f",
        copies=a_to_f_copies,
        link=ctx.link,
        layer_type="moe",
        layer_id=ctx.layer_id,
    )

    if not on_ffn and planner.cluster_config.af.transport_router_logits:
        arrivals = planner._append_router_logits(
            nodes=nodes,
            tokens=ctx.tokens,
            a_leader=a_leader,
            f_service_bindings=ctx.f_service_bindings,
            router_id=router_id,
            layer=ctx.layer,
            link=ctx.link,
            prefix=ctx.prefix,
            layer_id=ctx.layer_id,
            arrivals=arrivals,
        )
    return arrivals, multi_f_router


def _routed_outputs(planner, ctx, nodes, experts, arrivals, combine_ids, f_to_a_dtype):
    routed_outputs: list[_TransferCopy] = []
    for expert_id, bindings, ids, assignments in experts.routed:
        producer_ids: dict[int, str] = {}
        for binding in bindings:
            node_id = ids[binding.domain_rank]
            producer_ids[binding.domain_rank] = node_id
            nodes.append(
                planner._runtime_compute_node(
                    node_id=node_id,
                    operation="routed_expert",
                    stage="routed_expert",
                    predecessors=arrivals[node_id],
                    binding=binding,
                    layer_type="moe",
                    layer_id=ctx.layer_id,
                    token_count=len(assignments),
                    original_token_count=len(
                        {(item.request_id, item.token_id) for item in assignments}
                    ),
                    assignment_count=len(assignments),
                    output_token_count=len(assignments),
                    expert_ids=(expert_id,),
                    expert_workload=((expert_id, len(assignments)),),
                    routing_edges=tuple(
                        planner._routing_edge(assignment) for assignment in assignments
                    ),
                )
            )
        collective = planner._append_runtime_collective(
            nodes,
            node_id=f"{ctx.prefix}:routed:e{expert_id}:collective",
            domain=ctx.f_domain,
            dp_rank=bindings[0].dp_rank,
            bindings=bindings,
            producer_ids=producer_ids,
            after_stage="expert_compute",
            token_count=len(assignments),
            layer_type="moe",
            required=len(bindings) > 1,
            producer_layout="partial",
            routing_edges=tuple(
                planner._routing_edge(assignment) for assignment in assignments
            ),
        )
        items = tuple(
            (
                (assignment.request_id, assignment.token_id),
                f"request:{assignment.request_id}:token:{assignment.token_id}:"
                f"routed:k{assignment.top_k_index}:expert:{expert_id}",
                f"expert:{expert_id}:k{assignment.top_k_index}:"
                f"weight:{assignment.routing_weight:.17g}",
                planner._routing_edge(assignment),
            )
            for assignment in assignments
        )
        routed_outputs.extend(
            planner._output_copies(
                items=items,
                source_bindings=bindings,
                producer_ids=producer_ids,
                collective=collective,
                target_bindings=ctx.a_bindings,
                consumer_ids=combine_ids,
                tensor_layout="partial",
                transfer_dtype=f_to_a_dtype,
            )
        )
    return routed_outputs


def _shared_outputs(planner, ctx, nodes, experts, arrivals, combine_ids, f_to_a_dtype):
    shared_bindings = experts.shared_bindings
    shared_outputs: list[_TransferCopy] = []
    if shared_bindings:
        shared_compute_ids: dict[int, str] = {}
        for binding in shared_bindings:
            node_id = experts.shared_ids[binding.domain_rank]
            shared_compute_ids[binding.domain_rank] = node_id
            nodes.append(
                planner._runtime_compute_node(
                    node_id=node_id,
                    operation="shared_expert",
                    stage="shared_expert",
                    predecessors=arrivals[node_id],
                    binding=binding,
                    layer_type="moe",
                    layer_id=ctx.layer_id,
                    token_count=len(ctx.tokens),
                    original_token_count=len(ctx.tokens),
                    output_token_count=len(ctx.tokens),
                )
            )
        shared_collective = planner._append_runtime_collective(
            nodes,
            node_id=f"{ctx.prefix}:shared:collective",
            domain=ctx.f_domain,
            dp_rank=ctx.block.placement.f_dp_rank,
            bindings=shared_bindings,
            producer_ids=shared_compute_ids,
            after_stage="expert_compute",
            token_count=len(ctx.tokens),
            layer_type="moe",
            required=len(shared_bindings) > 1,
            producer_layout="partial",
        )
        shared_outputs.extend(
            planner._output_copies(
                items=tuple(
                    (
                        token,
                        f"request:{token[0]}:token:{token[1]}:shared",
                        "shared",
                        None,
                    )
                    for token in ctx.tokens
                ),
                source_bindings=shared_bindings,
                producer_ids=shared_compute_ids,
                collective=shared_collective,
                target_bindings=ctx.a_bindings,
                consumer_ids=combine_ids,
                tensor_layout="partial",
                transfer_dtype=f_to_a_dtype,
            )
        )
    return shared_outputs


def _combine(
    planner,
    ctx,
    nodes,
    f_to_a_copies,
    combine_ids,
    combine_routing_ready,
    routing_edges,
    *,
    has_shared,
):
    returned = planner._append_transfer_stage(
        nodes,
        logical_stage_id=f"{ctx.prefix}:f_to_a",
        operation="af_f_to_a",
        direction="f_to_a",
        copies=f_to_a_copies,
        link=ctx.link,
        layer_type="moe",
        layer_id=ctx.layer_id,
    )
    residual_ids: dict[int, str] = {}
    for binding in ctx.a_bindings:
        combine_id = combine_ids[binding.domain_rank]
        owner_slices = tuple(
            copy.tensor_slice
            for copy in f_to_a_copies
            if copy.target_binding.domain_rank == binding.domain_rank
        )
        nodes.append(
            planner._runtime_compute_node(
                node_id=combine_id,
                operation="weighted_combine",
                stage="weighted_combine",
                predecessors=returned[combine_id]
                + (
                    (combine_routing_ready[binding.domain_rank],)
                    if binding.domain_rank in combine_routing_ready
                    else ()
                ),
                binding=binding,
                layer_type="moe",
                layer_id=ctx.layer_id,
                token_count=len(ctx.tokens),
                original_token_count=len(ctx.tokens),
                assignment_count=len(ctx.snapshot.assignments),
                input_edge_count=(
                    len(ctx.snapshot.assignments)
                    + (len(ctx.tokens) if has_shared else 0)
                ),
                output_token_count=len(ctx.tokens),
                tensor_slices=owner_slices,
                source_layout="partial",
                target_layout="sharded",
                routing_edges=routing_edges,
            )
        )
        residual_id = f"{ctx.prefix}:residual:r{binding.domain_rank}"
        residual_ids[binding.domain_rank] = residual_id
        nodes.append(
            planner._runtime_compute_node(
                node_id=residual_id,
                operation="residual",
                stage="residual",
                predecessors=(combine_id,),
                binding=binding,
                layer_type="moe",
                layer_id=ctx.layer_id,
                token_count=len(ctx.tokens),
                original_token_count=len(ctx.tokens),
                output_token_count=len(ctx.tokens),
                source_layout="sharded",
                target_layout="sharded",
            )
        )
    planner._append_runtime_collective(
        nodes,
        node_id=f"{ctx.prefix}:residual:layout",
        domain=ctx.a_domain,
        dp_rank=ctx.block.placement.a_dp_rank,
        bindings=ctx.a_bindings,
        producer_ids=residual_ids,
        after_stage="residual",
        token_count=len(ctx.tokens),
        layer_type="moe",
        required=len(ctx.a_bindings) > 1,
        producer_layout="sharded",
        required_target_layout="replicated",
    )
