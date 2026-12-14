"""Validate provider costs and apply seeded timing variation after lookup."""

import hashlib
import math
import random
from dataclasses import replace

from TokenSim.config.protocol.common import _COLLECTIVE_OPERATIONS
from TokenSim.errors import SimulationStateError
from TokenSim.latency.rank.operator_table import prepare_query
from TokenSim.latency.rank.queries import MATCH_TYPES, ServiceEstimate, TransferQuery


def request_multiplier(seed, identity, request_id, cv):
    if not cv:
        return 1.0
    digest = hashlib.sha256(repr((seed, identity, request_id)).encode()).digest()
    normal = random.Random(int.from_bytes(digest[:16], "big")).gauss(0, 1)
    sigma = math.sqrt(math.log1p(cv * cv))
    return math.exp(sigma * normal - sigma * sigma / 2)


def perturb_service(
    estimate, config, block, layer, stage, *, network=False, query=None
):
    direction = getattr(query, "direction", None)
    collective = network and direction not in {"a_to_f", "f_to_a", None}
    cv = (
        (config.tp_cv if collective else config.network_cv)
        if network
        else config.compute_cv
    )
    rank_cv = config.rank_compute_cv if not network else 0
    participants = getattr(query, "physical_endpoints", ())
    tp_rank_cv = (
        config.tp_rank_cv
        if network
        and len(participants) > 1
        and getattr(query, "operation", None)
        in {"all_reduce", "all_gather", "reduce_scatter", "tp_collective"}
        else 0
    )
    if (
        not config.enabled
        or not (cv or rank_cv or tp_rank_cv)
        or not estimate.service_duration
    ):
        return estimate
    edges = getattr(query, "routing_edges", ()) if query is not None else ()
    requests = sorted(
        {edge.request_id for edge in edges} or set(block.request_ids), key=repr
    )
    # Work identities exclude submission order, owner placement and selected scheme.
    # Averaging models shared service variation; it imposes no batch-max penalty.
    identity = (
        "network" if network else "compute",
        layer,
        stage,
        block.phase,
        tuple(sorted(set(block.context_lengths))),
    )
    multiplier = sum(
        request_multiplier(config.seed, identity, r, cv) for r in requests
    ) / len(requests)
    if rank_cv:
        multiplier *= request_multiplier(
            config.seed,
            ("rank", layer, stage, tuple(sorted(set(block.context_lengths)))),
            getattr(query, "physical_worker", None) or block.source_a_worker_id,
            rank_cv,
        )
    if tp_rank_cv:
        multiplier *= max(
            request_multiplier(
                config.seed,
                ("tp-rank", layer, stage, tuple(sorted(set(block.context_lengths)))),
                endpoint,
                tp_rank_cv,
            )
            for endpoint in participants
        )
    fixed = (
        min(
            estimate.service_duration,
            (estimate.details.get("fixed_latency_us") or 0) / 1e6,
        )
        if network
        else 0
    )
    return replace(
        estimate,
        service_duration=fixed + (estimate.service_duration - fixed) * multiplier,
        details={
            **estimate.details,
            "synthetic_jitter": {
                "seed": config.seed,
                **(
                    {"tp_rank_cv": tp_rank_cv, "tp_participants": len(participants)}
                    if tp_rank_cv
                    else {}
                ),
                "request_cv": cv,
                "rank_compute_cv": rank_cv,
                "collective": collective,
                "multiplier": multiplier,
                "base_service_s": estimate.service_duration,
                "model": "mean_one_request_lognormal_average",
            },
        },
    )


def estimate_service(
    executor, provider, query, block, layer_id, stage
) -> ServiceEstimate:
    try:
        estimate = provider.estimate(query)
    except Exception as exc:
        raise SimulationStateError(
            f"AF estimate unsupported for iteration={block.iteration_id}, "
            f"block={block.block_id}, layer={layer_id}, stage={stage}, "
            f"model={getattr(query, 'model_id', '?')}, "
            f"domain={getattr(query, 'source_domain', '?')}, "
            f"rank={getattr(query, 'tp_rank', '?')}, "
            f"ep_rank={getattr(query, 'ep_rank', '?')}, "
            f"operation={getattr(query, 'operation', '?')}: {exc}"
        ) from exc
    if not isinstance(estimate, ServiceEstimate):
        raise SimulationStateError(
            f"AF provider returned {type(estimate).__name__} for "
            f"iteration={block.iteration_id}, block={block.block_id}, "
            f"layer={layer_id}, stage={stage}; expected ServiceEstimate"
        )
    duration = estimate.service_duration
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        valid = False
    else:
        valid = math.isfinite(duration) and duration >= 0
    if not valid:
        raise SimulationStateError(
            f"AF provider returned invalid service_duration={duration!r} for "
            f"iteration={block.iteration_id}, block={block.block_id}, "
            f"layer={layer_id}, stage={stage}"
        )
    if not isinstance(estimate.source_id, str) or not estimate.source_id:
        raise SimulationStateError(
            f"AF provider returned an empty source_id for iteration="
            f"{block.iteration_id}, block={block.block_id}, layer={layer_id}, "
            f"stage={stage}"
        )
    if not isinstance(estimate.dataset_version, str) or not estimate.dataset_version:
        raise SimulationStateError(
            f"AF provider returned an empty dataset_version for iteration="
            f"{block.iteration_id}, block={block.block_id}, layer={layer_id}, "
            f"stage={stage}"
        )
    if estimate.match_type not in MATCH_TYPES:
        raise SimulationStateError(
            f"AF provider returned invalid match_type={estimate.match_type!r} "
            f"for iteration={block.iteration_id}, block={block.block_id}, "
            f"layer={layer_id}, stage={stage}"
        )
    return perturb_service(
        estimate,
        executor.cluster_config.af.jitter_model,
        block,
        layer_id,
        stage,
        network=provider is executor.transfer_provider,
        query=query,
    )


def _endpoint_devices(executor, step):
    endpoint_workers = executor._endpoint_worker_bindings.get(step.physical_workers)
    if endpoint_workers is None:
        endpoint_workers = tuple(
            executor.resources.worker(
                executor.resources.worker_id_for_physical(identity)
            )
            for identity in step.physical_workers
        )
        executor._endpoint_worker_bindings[step.physical_workers] = endpoint_workers
    return endpoint_workers[0].hardware, endpoint_workers[-1].hardware


def transfer_query(executor, block, layer_id, link, step, resource_ids, *, is_control):
    source_device, target_device = _endpoint_devices(executor, step)
    effective_dtypes = executor._effective_dtypes(block.link_name)
    transfer_dtype = (
        effective_dtypes["a_to_f_dtype"]
        if step.direction == "a_to_f"
        else (
            effective_dtypes["f_to_a_dtype"]
            if step.direction == "f_to_a"
            else effective_dtypes["activation_dtype"]
        )
    )
    if is_control:
        transfer_dtype = step.metadata["wire_dtype"]
    is_collective = step.operation in _COLLECTIVE_OPERATIONS or step.operation in {
        "all_to_all",
        "tp_collective",
    }
    return prepare_query(
        executor.transfer_provider,
        TransferQuery,
        iteration_id=block.iteration_id,
        block_id=block.block_id,
        layer_id=layer_id,
        phase=block.phase,
        direction=step.direction,
        token_count=block.token_count,
        hidden_size=executor.hidden_size,
        dtype=transfer_dtype,
        source_device=source_device,
        target_device=target_device,
        network=step.network or link.network,
        operation=step.operation,
        collective_algorithm=step.metadata.get("collective_algorithm", "ring"),
        transport_backend=(
            step.metadata["transport_backend"]
            if is_control
            else (
                "pynccl"
                if executor.cluster_config.af.execution_protocol == "vllm_afd"
                else "unspecified"
            )
        ),
        link_group=link.resource_group,
        group_size=max(1, len(step.domain_ranks)),
        payload_bytes=step.payload_bytes,
        source_domain=step.source_domain,
        target_domain=step.target_domain,
        logical_participants=step.logical_participants,
        participant_ranks=step.domain_ranks,
        physical_endpoints=step.physical_workers,
        resource_identities=resource_ids,
        topology=executor._query_mapping(
            (
                ("participant_count", len(step.domain_ranks)),
                ("physical_endpoint_count", len(step.physical_workers)),
            )
        ),
        node_id=step.node_id,
        communication_kind=("collective" if is_collective else "endpoint_leg"),
        layer_type=step.layer_type,
        original_token_count=step.metadata.get(
            "original_token_count", block.token_count
        ),
        assignment_count=step.metadata.get("assignment_count"),
        weight_dtype=effective_dtypes["weight_dtype"],
        activation_dtype=effective_dtypes["activation_dtype"],
        kv_cache_dtype=effective_dtypes["kv_cache_dtype"],
        a_to_f_dtype=effective_dtypes["a_to_f_dtype"],
        f_to_a_dtype=effective_dtypes["f_to_a_dtype"],
        logical_stage_id=step.logical_stage_id,
        leg_id=step.leg_id,
        source_endpoint=step.source_endpoint,
        target_endpoint=step.target_endpoint,
        participant_endpoints=step.participant_endpoints,
        tensor_slices=step.tensor_slices,
        source_layout=step.source_layout,
        target_layout=step.target_layout,
        fabric=step.resource_group,
        resource_group=step.resource_group,
        resource_lane=step.resource_lane,
        logical_input_bytes_per_rank=step.logical_input_bytes_per_rank,
        logical_output_bytes_per_rank=step.logical_output_bytes_per_rank,
        routing_edges=step.routing_edges,
    )
