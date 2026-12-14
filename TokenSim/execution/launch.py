"""Physical launches shared by compatible owner slices."""

from collections import Counter
from dataclasses import dataclass
from math import ceil

from TokenSim.comm.collective_types import CollectiveQuery
from TokenSim.deployment.tensors import REDUCE

from .queues import network_resources


@dataclass(slots=True, eq=False)
class Slice:
    batch: object
    parents: tuple
    tokens: int
    ready: float
    done: object = None
    cancelled: bool = False
    group: list | None = None
    released: object = None
    offset: int = 0
    histogram: dict | None = None

    @property
    def owner(self):
        return self.batch.worker.id

    def complete(self):
        if self.done is not None and not self.cancelled:
            self.done.succeed((self.parents, None))


def _assignments(members, step):
    counts = Counter()
    for member in members:
        batch = member.batch
        if step.fused_experts:
            counts.update(batch.experts)
            continue
        # Each assigned row belongs to exactly one expert on this shard.
        begin = member.offset
        end = begin + member.tokens
        cursor = 0
        for expert in step.binding.experts:
            stop = cursor + batch.experts.get(expert, 0)
            counts[expert] += max(0, min(stop, end) - max(cursor, begin))
            cursor = stop
    return counts


def launch(members, step, workers):
    batch = members[0].batch
    rows = sum(m.tokens for m in members)
    b = step.binding
    name = step.name
    experts = _assignments(members, step) if b.experts else {}
    estimate, components = max(
        (
            batch.costs.for_rank(w, len(workers), batch.layer).estimate(
                step, rows, batch.shape, experts
            )
            for w in workers
        ),
        key=lambda item: item[0].latency_us,
    )
    # Keep provenance per rank and count the latency of the critical rank once.
    for component, us in components:
        batch.worker.latency_backend.stats.record_component(component, us * 1e-6)
    if b.experts:
        for m in members:
            assignments = (
                m.tokens * batch.model.moe.num_experts_per_tok
                if step.fused_experts
                else m.tokens
            )
            load = m.batch.expert_load
            load[workers[0]] = load.get(workers[0], 0) + assignments
        batch.expert_costs.append(estimate.latency_us * 1e-6)
    resources = tuple(f"worker:{w}" for w in workers)
    yield from batch.interval(
        "+".join(step.outputs),
        workers,
        resources,
        estimate.latency_us * 1e-6,
        estimate.source_id,
        estimate.match_type,
        (),
        rows,
        members=members,
    )
    gather = step.gathers_logits(batch.model)
    if (name in REDUCE or gather or b.experts) and len(workers) > 1:
        operation = "all_gather" if gather else "all_reduce"
        width = b.operation.width
        if gather:
            width = ceil(width / len(workers)) * len(workers)
        nbytes = ceil(rows * width * batch.bytes)
        query = CollectiveQuery(
            operation,
            nbytes,
            batch.plan.topology.layout(workers),
            batch.model.activation_dtype,
        )
        reduction = batch.costs.links[workers[0]].estimate(query)
        resources += network_resources(
            batch.executor, query.layout, workers, workers, collective=True
        )
        batch.record("tp_collective", workers, nbytes, reduction)
        yield from batch.interval(
            operation,
            workers,
            resources,
            reduction.latency_s,
            reduction.source_id,
            reduction.match_type,
            (),
            rows,
            category="collective",
            nbytes=nbytes,
            members=members,
        )
    for member in members:
        member.complete()


def run_kernel(batch, step, workers, parents, rows):
    executor = batch.executor
    pool = step.binding.pool
    policy = executor.policies.get(pool)
    if policy is None or step.name == "attention_kernel":
        # Attention is keyed by the entire request/context distribution.
        member = Slice(batch, parents, rows, batch.env.now)
        yield from launch([member], step, workers)
        return member.parents
    key = (
        pool,
        batch.layer,
        step.outputs,
        workers,
        step.binding.experts,
        batch.phase,
        batch.model.activation_dtype,
        step.binding.operation.weights,
    )
    limit = policy.max_tokens or executor.max_rows
    for offset in range(0, rows, limit):
        if batch.cancelled:
            break
        member = Slice(
            batch,
            parents,
            min(rows - offset, limit),
            batch.env.now,
            batch.env.event(),
            offset=offset,
        )
        parents = yield from executor.operation_queue.submit(
            key, member, limit, policy.wait_us, launch, step, workers
        )
    return parents
