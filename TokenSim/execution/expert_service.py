"""Issue cross-DP expert work at the dispatch boundary of a ready layer."""

from collections import Counter
from contextlib import nullcontext

from TokenSim.comm.collective_types import EPAllToAllQuery
from TokenSim.latency.operator_table.work_shapes import moe_key

from .launch import Slice
from .queues import network_resources


def submit_experts(batch, stage, tails):
    workers = batch.plan.physical_group(stage.parallel_communicator.ep_group())
    rows = sum(r.query_tokens for r in batch.requests)
    executor = batch.executor
    policy = executor.policies.get(batch.owner_pool)
    limit = policy.max_tokens if policy and policy.max_tokens else executor.max_rows
    key = ("ep", workers, batch.layer, batch.phase, stage.hardware, batch.owner_pool)
    credit = executor.credits.get(batch.owner_pool)
    for offset, histogram in _histograms(batch, rows, limit):
        with credit.request() if credit else nullcontext() as permit:
            if permit is not None:
                yield permit
            if batch.cancelled:
                break
            member = Slice(
                batch,
                tails,
                min(rows - offset, limit),
                batch.env.now,
                batch.env.event(),
                histogram=histogram,
            )
            tails = yield from executor.operation_queue.submit(
                key, member, limit, policy.wait_us if policy else 0, _serve, workers
            )
    batch.expert_counted = True
    return tails


def _histograms(batch, rows, limit):
    router = batch.expert_backend.expert_routing
    explicit = any(
        router._provided_assignments(r, phase)[0] is not None
        for phase, requests in batch.by_phase.items()
        for r in requests
    )
    if rows <= limit and not explicit:
        if batch.experts is None:
            batch.experts = router.histogram_for_step(
                batch.requests, layer_id=batch.layer
            )
        yield 0, batch.experts
        return
    # Splitting a histogram alone cannot identify the experts of each token.
    parts = [Counter() for _ in range(0, rows, limit)]
    tokens = {}
    for phase, requests in batch.by_phase.items():
        snapshot = router.snapshot_for_layer(
            requests,
            iteration_id=batch.iteration,
            phase=phase,
            decode_step=max(r.generation_idx for r in requests),
            layer_id=batch.layer,
            a_dp_rank=batch.worker.dp_rank,
        )
        for item in snapshot.assignments:
            index = tokens.setdefault((item.request_id, item.token_id), len(tokens))
            parts[index // limit][item.expert_id] += 1
    for i, part in enumerate(parts):
        yield i * limit, part


def _serve(members, workers):
    batch = members[0].batch
    backend = batch.expert_backend
    total = sum(m.tokens for m in members)
    largest = max(m.tokens for m in members)
    histogram = Counter()
    for m in members:
        histogram.update(m.histogram)
    load = backend._per_rank_load(histogram)
    base, delay, estimate = backend.expert_cost(total, largest, load)
    duration = (base + delay) * 1e-6
    backend.stats.record_component("moe", duration)
    for m in members:
        owner = m.batch
        local = m.histogram if not owner.expert_counted else {}
        primary = m is members[0]
        owner.expert_backend.moe_stats.record_step(
            histogram=local,
            per_rank_load=owner.expert_backend._per_rank_load(local),
            compute_latency=base * 1e-6 if primary else 0,
            straggler_latency=delay * 1e-6 if primary else 0,
            all2all_event_count=int(primary and not owner.expert_counted),
        )
    # The all-to-all cost model accepts per-sender payload. The slowest
    # participating sender determines the synchronous communication interval.
    model = batch.model
    layout = batch.plan.topology.layout(workers)
    query = EPAllToAllQuery(
        layout,
        largest,
        model.hidden_size,
        model.moe.num_experts_per_tok,
        model.moe.num_experts,
        model.activation_dtype,
        backend.parallel_config.all2all_backend,
        batch.bytes,
    )
    transfer = batch.costs.links[workers[0]].ep_all2all(query)
    payload = int(
        total * model.hidden_size * model.moe.num_experts_per_tok * batch.bytes
    )
    batch.record("ep_all2all", workers, 2 * payload, transfer)
    devices = tuple(f"worker:{w}" for w in workers)
    ports = network_resources(batch.executor, layout, workers, workers, collective=True)
    for name in ("dispatch", "moe_module", "combine"):
        if name == "moe_module":
            yield from batch.interval(
                name,
                workers,
                devices,
                duration,
                estimate.source_id,
                estimate.match_type,
                (),
                total,
                members=members,
                details=dict(
                    table="moe", shape=moe_key(backend, total), expert_load=load
                ),
            )
        else:
            seconds = transfer.detail["phase_latency_us"][name] * 1e-6
            yield from batch.interval(
                name,
                workers,
                devices + ports,
                seconds,
                transfer.source_id,
                transfer.match_type,
                (),
                total,
                category="collective",
                nbytes=payload,
                members=members,
            )
    for m in members:
        m.complete()
