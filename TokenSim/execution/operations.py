"""Bind dynamic rows to a compiled layer and schedule its physical operations."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import count
from math import ceil

from TokenSim.comm.resources import DomainScheduler
from TokenSim.comm.collectives import CollectiveQuery
from TokenSim.deployment.tensors import (
    REDUCE,
    SHARDED,
    copies,
    kv_transfers,
    projection_transfers,
)
from TokenSim.hardware.device import dtype_bytes
from TokenSim.latency.operations import PlacementCosts
from TokenSim.trace.events import TraceEvent
from .batch import join


@dataclass(frozen=True, slots=True, eq=False)
class Output:
    workers: tuple[int, ...]
    width: int
    rows: int
    name: str
    predecessors: tuple[str, ...]


def bind_operations(executor, engine):
    """Allocate the shared physical queues once per run."""
    executor.costs = PlacementCosts(engine)
    executor.links = engine.hardware.links
    executor.queue = DomainScheduler(
        engine.env,
        (
            f"{resource}:{worker.id}"
            for worker in engine.workers
            for resource in ("worker", "send", "receive", "link")
        ),
    )
    executor.submissions = count()
    executor.replicas = {}


def transfer_cost(executor, source, target, nbytes):
    topology = executor.plan.topology
    group = (source, target)
    layout = topology.layout(group)
    link = topology.topology.level_link(layout.lowest_common_level, executor.links)
    keys = (
        (f"send:{source}", f"receive:{target}")
        if link.duplex == "full"
        else tuple(f"link:{i}" for i in group)
    )
    return keys, executor.costs.links[source].point_to_point(nbytes, layout)


class Batch:
    def __init__(self, executor, worker, phase, requests):
        self.executor = executor
        self.engine = worker.engine
        self.worker = worker
        self.env = worker.env
        self.plan = executor.plan
        self.model = worker.model_spec
        self.costs = executor.costs
        self.requests = requests
        self.request_ids = tuple(r.id for r in requests)
        self.phase = "prefill" if phase is self.plan.prefill else "decode"
        self.rows = sum(r.query_tokens for r in requests)
        self.logits = sum(
            r.logits_tokens
            for r in requests
            if r.num_computed_tokens + r.query_tokens >= r.context_len
        )
        self.bytes = dtype_bytes(self.model.activation_dtype)
        self.replicas = dict.fromkeys(phase.kv_pools, worker.dp_rank)
        self.trace = self.engine.trace_session
        self.iteration = executor._next_iteration_id
        executor._next_iteration_id += 1
        self.serial = count()
        self.external = {}
        self.experts = {}
        self.expert_load = {}
        self.expert_costs = []
        self.layer = 0
        if self.trace is not None:
            self.trace.endpoint_transfers.sync()
            self.iteration = self.trace.iteration
            self.trace.iteration += 1
            self.external = dict(
                self.trace.request_tails[r]
                for r in self.request_ids
                if r in self.trace.request_tails
            )

    def workers(self, binding):
        pool = self.plan.deployment.pools[binding.pool]
        if pool.name not in self.replicas:
            replica = self.executor.replicas.get(pool.name, 0)
            self.executor.replicas[pool.name] = (replica + 1) % pool.dp
            self.replicas[pool.name] = replica
        replica = self.replicas[pool.name]
        ids = self.plan.worker_ids
        if binding.experts and pool.ep > 1:
            group = pool.parallel.expert_parallel_group(replica, 0)
            return (ids[binding.devices[group]],)
        start = replica * pool.tp
        return tuple(ids[d] for d in binding.devices[start : start + pool.tp])

    def interval(
        self,
        operation,
        workers,
        resources,
        duration,
        source,
        match,
        parents,
        rows,
        *,
        category="compute",
        nbytes=None,
    ):
        identity = next(self.executor.submissions)
        if self.trace is None:
            yield from self.executor.queue.run(resources, duration, (identity,))
            return ()
        node = f"step:{self.iteration}:{next(self.serial)}"

        def begin(ready, start):
            end = start + duration
            self.trace.active_operations[node] = TraceEvent(
                iteration_id=self.iteration,
                block_id=self.worker.id,
                layer_id=self.layer,
                phase=self.phase,
                event_type=category,
                operation=operation,
                worker_id=workers[0],
                resource_id=resources[0],
                resource_ids=resources,
                node_id=node,
                predecessor_ids=parents,
                ready_at=ready,
                start_at=start,
                end_at=end,
                queue_duration=start - ready,
                service_duration=end - start,
                request_count=len(self.requests),
                token_count=rows,
                payload_bytes=nbytes,
                source_id=source,
                match_type=match,
                run_phase=self.trace.run_phase,
                details=dict(
                    request_ids=self.request_ids,
                    participants=workers,
                    device_id=self.engine.workers[workers[0]].hardware,
                ),
            )

        try:
            ready, start, end = yield from self.executor.queue.run(
                resources, duration, (identity,), on_start=begin
            )
            if node not in self.trace.active_operations:
                begin(ready, start)
            self.trace.recorder.record(self.trace.active_operations[node])
        finally:
            self.trace.active_operations.pop(node, None)
        return (node,)

    def transfer(self, copy, parents, rows, completed, operation="activation"):
        group = (copy.source, copy.target)
        resources, estimate = transfer_cost(
            self.executor, copy.source, copy.target, copy.nbytes
        )
        self.record(operation, group, copy.nbytes, estimate)
        event = yield from self.interval(
            operation,
            group,
            resources,
            estimate.latency_s,
            estimate.source_id,
            estimate.match_type,
            parents,
            rows,
            category="transfer",
            nbytes=copy.nbytes,
        )
        completed.extend(event)

    def record(self, name, group, nbytes, estimate):
        self.worker.parallel_communicator._record(
            name, group[-1], nbytes, estimate.latency_s, group, estimate
        )

    def route(self, inputs, workers, name, rows):
        dependencies = []
        jobs = []
        transfers_by_value = {}
        for value in inputs:
            if value is None:
                continue
            payload_rows = min(rows, value.rows) if name == "lm_head" else value.rows
            if name == "routed_experts":
                payload_rows = rows
            nbytes = ceil(value.width * payload_rows * self.bytes)
            if value.name == "router":
                nbytes = (
                    payload_rows
                    * (
                        1
                        if name == "routed_experts"
                        else self.model.moe.num_experts_per_tok
                    )
                    * 8
                )
            sharded = name in (
                "attention_kernel",
                "o_proj",
                "activation",
                "down_proj",
                "logit_softcap",
            )
            key = (value, workers, sharded, nbytes)
            if key in self.arrivals:
                dependencies.extend(self.arrivals[key])
                continue
            if value.name == "qkv_proj":
                transfers = projection_transfers(
                    self.model,
                    self.layer,
                    value.workers,
                    workers,
                    payload_rows,
                    self.bytes,
                )
            else:
                transfers = copies(
                    value.workers,
                    workers,
                    nbytes,
                    src_sharded=value.name in SHARDED,
                    dst_sharded=sharded,
                )
            if transfers:
                completed = transfers_by_value[key] = []
                jobs.extend(
                    self.transfer(copy, value.predecessors, payload_rows, completed)
                    for copy in transfers
                )
            else:
                dependencies.extend(value.predecessors)
        if len(jobs) > 1:
            yield from join(self.env, jobs)
        elif jobs:
            yield from jobs[0]
        for key, arrived in transfers_by_value.items():
            dependencies.extend(arrived)
            if name != "routed_experts":
                self.arrivals[key] = tuple(arrived)
        return tuple(dict.fromkeys(dependencies))

    def run_one(self, step, inputs):
        b = step.binding
        name = step.name
        rows = (
            self.logits
            if name in ("lm_head", "logit_softcap", "final_norm", "token_selection")
            else self.rows
        )
        if b.experts:
            rows = sum(self.experts.get(e, 0) for e in b.experts)
        if not rows:
            return None
        workers = self.workers(b)
        parents = yield from self.route(inputs, workers, name, rows)
        estimate = max(
            (
                self.costs.for_rank(w, len(workers), self.layer).estimate(
                    step, rows, self.requests, self.experts
                )
                for w in workers
            ),
            key=lambda e: e.latency_us,
        )
        if b.experts:
            self.expert_load[workers[0]] = self.expert_load.get(workers[0], 0) + rows
            self.expert_costs.append(estimate.latency_us * 1e-6)
        resources = tuple(f"worker:{i}" for i in workers)
        parents = yield from self.interval(
            "+".join(step.outputs),
            workers,
            resources,
            estimate.latency_us * 1e-6,
            estimate.source_id,
            estimate.match_type,
            parents,
            rows,
        )
        gather = name in ("lm_head", "logit_softcap") and (
            name == "logit_softcap" or not self.model.block_layout.logit_softcap
        )
        if (name in REDUCE or gather or b.experts) and len(workers) > 1:
            operation = "all_gather" if gather else "all_reduce"
            nbytes = ceil(rows * b.operation.width * self.bytes)
            query = CollectiveQuery(
                operation,
                nbytes,
                self.plan.topology.layout(workers),
                self.model.activation_dtype,
            )
            reduction = self.costs.links[workers[0]].estimate(query)
            self.record("tp_collective", workers, nbytes, reduction)
            parents = yield from self.interval(
                operation,
                workers,
                resources,
                reduction.latency_s,
                reduction.source_id,
                reduction.match_type,
                parents,
                rows,
                category="collective",
                nbytes=nbytes,
            )
        return Output(
            workers,
            b.operation.width * len(step.outputs),
            rows,
            "logits" if gather else name,
            parents,
        )

    def run_layer(self, steps, previous):
        self.arrivals = {}
        outputs = {-1: previous}
        # Dense layers normally form a chain. Only a fork needs SimPy processes.
        tasks = {}

        def run(index, step):
            pending = [
                tasks[i] for i in step.parents if i in tasks and i not in outputs
            ]
            if pending:
                yield self.env.all_of(pending)
            outputs[index] = yield from self.run_one(
                step, [outputs[i] for i in step.parents]
            )

        for index, step in enumerate(steps):
            if index - 1 not in step.parents or tasks:
                tasks[index] = self.env.process(run(index, step))
            elif index + 1 < len(steps) and index not in steps[index + 1].parents:
                tasks[index] = self.env.process(run(index, step))
            else:
                yield from run(index, step)
        if tasks:
            from .batch import wait_all

            yield from wait_all(self.env, tuple(tasks.values()))
        return next(
            outputs[i] for i in reversed(range(len(steps))) if outputs[i] is not None
        )

    def move_context(self, requests):
        # The owner keeps its logical pages pinned while this batch is running.
        jobs = []
        tails = []
        for request in requests:
            count = request.num_computed_tokens
            transfers = kv_transfers(
                self.plan, self.model, self.worker.dp_rank, self.worker.dp_rank, count
            )
            jobs.extend(
                self.transfer(copy, tuple(self.external), count, tails, "kv_handoff")
                for copy in transfers
            )
        if jobs:
            yield from join(self.env, jobs)
        return tuple(tails) or tuple(self.external)


def execute_operations(executor, worker, phase, requests):
    start = executor.env.now
    batch = Batch(executor, worker, phase, requests)
    tails = tuple(batch.external)
    if phase is batch.plan.decode and batch.plan.local_handoff:
        handoffs = [
            r for r in requests if r.generation_idx == 1 and not r.needs_recompute
        ]
        if handoffs:
            tails = yield from batch.move_context(handoffs)
    previous = Output(batch.workers(phase.layers[0][0]), 1, batch.rows, "input", tails)
    worker.latency_backend.stats.step_count += 1
    counted = False
    for layer, steps in enumerate(phase.steps):
        batch.layer = layer
        routed = any(step.binding.experts for step in steps)
        if routed:
            router = worker.latency_backend.expert_routing
            snapshot = router.snapshot_for_layer(
                requests,
                iteration_id=batch.iteration,
                phase=batch.phase,
                decode_step=max(r.generation_idx for r in requests),
                layer_id=layer,
                a_dp_rank=worker.dp_rank,
            )
            batch.experts = snapshot.histogram
            batch.expert_load = {}
            batch.expert_costs = []
        previous = yield from batch.run_layer(steps, previous)
        if routed:
            # Keep the existing per-step load denominator even when successive
            # layers have different routing decisions.
            worker.latency_backend.moe_stats.record_step(
                histogram={} if counted else batch.experts,
                per_rank_load={} if counted else batch.expert_load,
                compute_latency=max(batch.expert_costs, default=0),
                straggler_latency=0,
                all2all_event_count=int(len(batch.expert_load) > 1),
            )
            counted = True
    if batch.trace is not None:
        batch.trace._complete(batch.iteration, batch.external)
        for request_id in batch.request_ids:
            batch.trace.request_tails[request_id] = (
                previous.predecessors[0],
                batch.env.now,
            )
    return batch.env.now - start
