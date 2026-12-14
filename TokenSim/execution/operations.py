"""Bind dynamic rows to a compiled layer and schedule its physical operations."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import count
from math import ceil

from TokenSim.comm.collectives import CollectiveQuery
from TokenSim.deployment.tensors import (
    REDUCE,
    SHARDED_INPUTS,
    activation_transfers,
    kv_transfers,
)
from TokenSim.hardware.device import dtype_bytes
from .queues import network_resources, transfer_cost
from TokenSim.trace.events import TraceEvent
from .batch import join


@dataclass(frozen=True, slots=True, eq=False)
class Output:
    workers: tuple[int, ...]
    width: int
    rows: int
    name: str
    predecessors: tuple[str, ...]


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
        self.by_phase = {}
        for request in requests:
            self.by_phase.setdefault(
                "prefill" if request.is_prefill else "decode", []
            ).append(request)
        self.phase = next(iter(self.by_phase)) if len(self.by_phase) == 1 else "mixed"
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
        return self.plan.worker_group(binding, self.replicas[pool.name])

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
        details=None,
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
                    details or {},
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
        self.worker.latency_backend.stats.record_component("comm", estimate.latency_s)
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
            key = (value, workers, name in SHARDED_INPUTS, payload_rows)
            if name != "routed_experts" and key in self.arrivals:
                dependencies.extend(self.arrivals[key])
                continue
            transfers = activation_transfers(
                self.model,
                self.layer,
                value.workers,
                workers,
                value.name,
                name,
                value.width,
                payload_rows,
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
            if name in ("lm_head", "logit_softcap", "token_selection")
            else self.rows
        )
        if b.experts and not step.fused_experts:
            rows = sum(self.experts.get(e, 0) for e in b.experts)
        if not rows:
            return None
        workers = self.workers(b)
        parents = yield from self.route(inputs, workers, step.consumer, rows)
        estimate, components = max(
            (
                self.costs.for_rank(w, len(workers), self.layer).estimate(
                    step, rows, self.shape, self.experts
                )
                for w in workers
            ),
            key=lambda item: item[0].latency_us,
        )
        # A synchronous launch completes at its slowest rank. Preserve lookup
        # provenance for every rank but account the elapsed components once.
        for component, us in components:
            self.worker.latency_backend.stats.record_component(component, us * 1e-6)
        if b.experts:
            self.expert_load[workers[0]] = self.expert_load.get(workers[0], 0) + sum(
                self.experts.get(e, 0) for e in b.experts
            )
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
            width = b.operation.width
            if gather:
                width = ceil(width / len(workers)) * len(workers)
            nbytes = ceil(rows * width * self.bytes)
            query = CollectiveQuery(
                operation,
                nbytes,
                self.plan.topology.layout(workers),
                self.model.activation_dtype,
            )
            reduction = self.costs.links[workers[0]].estimate(query)
            resources += network_resources(
                self.executor, query.layout, workers, workers, collective=True
            )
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
            step.width,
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
        # A prefill hit proves only the original layout. The first decode
        # materializes the other layout on the same pinned logical pages.
        manager = getattr(self.worker.scheduler, "block_manager", None)
        layout = self.plan.decode
        pending = {}
        jobs = []
        tails = []
        for request in requests:
            if request.cancel_requested:
                continue
            count = request.num_computed_tokens
            if manager is not None:
                blocks = manager.block_table.get_blocks(request.id)
                for block in blocks[: count // manager.block_size]:
                    if not block.cached:
                        continue
                    if block.decode_layout is layout:
                        count -= manager.block_size
                    else:
                        # Requests sharing the same physical page await one copy.
                        readers = pending.setdefault((block, block.content_epoch), [])
                        if readers:
                            count -= manager.block_size
                        readers.append(request)
            if not count:
                continue
            transfers = kv_transfers(
                self.plan, self.model, self.worker.dp_rank, self.worker.dp_rank, count
            )
            jobs.extend(
                self.transfer(copy, tuple(self.external), count, tails, "kv_handoff")
                for copy in transfers
            )
        if jobs:
            yield from join(self.env, jobs)
            for (block, epoch), readers in pending.items():
                if block.content_epoch == epoch and any(
                    not reader.cancel_requested for reader in readers
                ):
                    block.decode_layout = layout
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
    if phase.whole_forward:
        from .batch import queued_forward

        tails = yield from queued_forward(batch, tails)
    else:
        tails = yield from run_placed(batch, phase, tails)
    if batch.trace is not None:
        batch.trace._complete(batch.iteration, batch.external)
        for request_id in batch.request_ids:
            batch.trace.request_tails[request_id] = (tails[0], batch.env.now)
    return batch.env.now - start


def run_placed(batch, phase, tails):
    worker, requests = batch.worker, batch.requests
    batch.shape = worker.latency_backend.forward_shape(requests)
    batch.rows = batch.shape.tokens
    batch.logits = batch.shape.logits
    previous = Output(batch.workers(phase.layers[0][0]), 1, batch.rows, "input", tails)
    worker.latency_backend.stats.step_count += 1
    overhead = worker.device.step_overhead_us.value * 1e-6
    if overhead:
        worker.latency_backend.stats.record_component("overhead", overhead)
        ready = yield from batch.interval(
            "step_overhead",
            previous.workers,
            tuple(f"worker:{w}" for w in previous.workers),
            overhead,
            worker.hardware,
            "configured",
            tails,
            batch.rows,
        )
        previous = Output(previous.workers, 1, batch.rows, "input", ready)
    counted = False
    fused_histogram = None
    for layer, steps in enumerate(phase.steps):
        batch.layer = layer
        routed = any(step.binding.experts for step in steps)
        if routed:
            router = worker.latency_backend.expert_routing
            if any(step.fused_experts for step in steps):
                if fused_histogram is None:
                    fused_histogram = router.histogram_for_step(requests)
                batch.experts = fused_histogram
            else:
                batch.experts = Counter()
                for route_phase, group in batch.by_phase.items():
                    snapshot = router.snapshot_for_layer(
                        group,
                        iteration_id=batch.iteration,
                        phase=route_phase,
                        decode_step=max(r.generation_idx for r in group),
                        layer_id=layer,
                        a_dp_rank=worker.dp_rank,
                    )
                    batch.experts.update(snapshot.histogram)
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
    return previous.predecessors
