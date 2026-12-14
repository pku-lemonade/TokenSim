"""Bind dynamic rows to a compiled layer and schedule its physical operations."""

from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import count

from TokenSim.block.ranges import LocalCopies
from TokenSim.deployment.tensors import (
    SHARDED_INPUTS,
    activation_transfers,
    kv_transfers,
)
from TokenSim.hardware.device import dtype_bytes
from TokenSim.latency.operator_table.forward_capture import ForwardCapture
from TokenSim.trace.events import TraceEvent, forward_metadata

from .events import join, wait_all
from .expert_service import submit_experts
from .launch import run_kernel
from .queues import network_resources, transfer_cost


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
        self.owner_pool = phase.owner
        self.costs = executor.costs
        self.requests = requests
        self.request_ids = tuple(r.id for r in requests)
        self.by_phase = {}
        for request in requests:
            self.by_phase.setdefault(
                "prefill" if request.is_prefill else "decode", []
            ).append(request)
        self.phase, self.work_details = forward_metadata(requests)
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

    @property
    def cancelled(self):
        return all(req.cancel_requested for req in self.requests)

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
        members=None,
    ):
        identity = next(self.executor.submissions)
        if self.trace is None:
            yield from self.executor.queue.run(resources, duration, (identity,))
            return ()
        participants = [(m.batch, m) for m in members] if members else [(self, None)]
        shared = len(participants) > 1
        nodes = []

        def begin(ready, start):
            group = f"service:{identity}" if shared else None
            for batch, member in participants:
                node = f"step:{batch.iteration}:{next(batch.serial)}"
                nodes.append(node)
                arrival = member.ready if member else ready
                info = dict(
                    details or {},
                    request_ids=batch.request_ids,
                    participants=workers,
                    device_id=self.engine.workers[workers[0]].hardware,
                    **batch.work_details,
                )
                if shared:
                    info.update(
                        batch_tokens=rows,
                        member_tokens=member.tokens,
                        owners=tuple(m.owner for m in members),
                    )
                self.trace.active_operations[node] = TraceEvent(
                    iteration_id=batch.iteration,
                    block_id=batch.worker.id,
                    layer_id=batch.layer,
                    phase=batch.phase,
                    event_type=category,
                    operation=operation,
                    worker_id=workers[0],
                    resource_id=resources[0],
                    resource_ids=resources,
                    node_id=node,
                    predecessor_ids=member.parents if member else parents,
                    ready_at=arrival,
                    start_at=start,
                    end_at=start + duration,
                    queue_duration=start - arrival,
                    service_duration=duration,
                    request_count=len(batch.requests),
                    token_count=rows,
                    payload_bytes=nbytes,
                    source_id=source,
                    match_type=match,
                    run_phase=self.trace.run_phase,
                    execution_group_id=group,
                    input_ready_at=arrival if shared else None,
                    resource_queue_intervals=((ready, start),) if shared else None,
                    details=info,
                )
                if member:
                    member.parents = (node,)
                    member.ready = start + duration

        try:
            ready, start, end = yield from self.executor.queue.run(
                resources, duration, (identity,), on_start=begin
            )
            if not nodes:
                begin(ready, start)
            for node in nodes:
                self.trace.recorder.record(self.trace.active_operations[node])
        finally:
            for node in nodes:
                self.trace.active_operations.pop(node, None)
        return tuple(nodes)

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
        if self.cancelled:
            return None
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
        credit = self.executor.credits.get(b.pool)
        with credit.request() if credit else nullcontext() as permit:
            if permit is not None:
                yield permit
            if self.cancelled:
                return None
            parents = yield from self.route(inputs, workers, step.consumer, rows)
            if self.cancelled:
                return None
            parents = yield from run_kernel(self, step, workers, parents, rows)
        return Output(
            workers,
            step.width,
            rows,
            "logits" if step.gathers_logits(self.model) else name,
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
            yield from wait_all(self.env, tuple(tasks.values()))
        return next(
            (outputs[i] for i in reversed(range(len(steps))) if outputs[i] is not None),
            previous,
        )

    def move_context(self, requests):
        manager = getattr(self.worker.scheduler, "block_manager", None)
        copies = LocalCopies(self.model, self.plan.decode, manager)
        jobs = []
        tails = []
        for request in requests:
            if request.cancel_requested:
                continue
            missing = copies.prepare(request)
            if not missing.tokens:
                continue
            rank = self.worker.dp_rank
            for copy in kv_transfers(self.plan, self.model, rank, rank, missing):
                jobs.append(
                    self.transfer(
                        copy, tuple(self.external), missing.tokens, tails, "kv_handoff"
                    )
                )
        if jobs:
            yield from join(self.env, jobs)
            copies.commit()
        return tuple(tails) or tuple(self.external)


def queued_forward(batch, tails):
    """Schedule the same forward estimate at its physical resource boundaries."""
    executor = batch.executor
    captures = batch.trace.forward_capture if batch.trace else executor.captures
    for stage in batch.worker.forward_stages:
        if stage.id not in captures:
            captures[stage.id] = ForwardCapture(stage)
        backend = stage.latency_backend
        defer = (
            backend.ep_enabled
            and not backend.native_moe
            and backend.moe_step is None
            and stage.parallel_config.expert_parallel_replicas_per_group > 1
        )
        _, segments = captures[stage.id].estimate(batch.requests, defer_experts=defer)
        if defer:
            batch.experts = None
            batch.expert_counted = False
            batch.expert_backend = backend
        ranks = batch.plan.physical_group(stage.parallel_communicator.tp_group())
        for segment in segments:
            if batch.cancelled:
                return tails
            details = segment.details
            if details.get("deferred"):
                batch.layer = segment.layer
                tails = yield from submit_experts(batch, stage, tails)
                continue
            workers = (
                batch.plan.physical_group(details["participants"])
                if "participants" in details
                else ranks
            )
            keys = tuple(f"worker:{w}" for w in ranks)
            category = segment.category
            if category == "collective":
                layout = executor.plan.topology.layout(workers)
                if segment.operation == "send_recv":
                    category = "transfer"
                    keys = network_resources(executor, layout, workers[:1], workers[1:])
                else:
                    keys += network_resources(
                        executor, layout, workers, workers, collective=True
                    )
            batch.layer = segment.layer
            tails = yield from batch.interval(
                segment.operation,
                workers,
                keys,
                segment.seconds,
                details.get("latency_source", segment.source),
                details.get("match_type", segment.match),
                tails,
                details["tokens"],
                category=category,
                nbytes=details.get("payload_bytes"),
                details=details,
            )
    return tails


def execute_operations(executor, worker, phase, requests):
    start = executor.env.now
    batch = Batch(executor, worker, phase, requests)
    tails = tuple(batch.external)
    if phase is batch.plan.decode and batch.plan.local_handoff:
        handoffs = [
            r
            for r in requests
            if r.num_computed_tokens
            and (
                r.recompute_tokens == r.remaining_context_tokens
                if r.needs_recompute
                else r.generation_idx == 1
            )
        ]
        if handoffs:
            tails = yield from batch.move_context(handoffs)
    if phase.whole_forward:
        tails = yield from queued_forward(batch, tails)
    else:
        tails = yield from run_placed(batch, phase, tails)
    if batch.trace is not None:
        batch.trace._complete(batch.iteration, batch.external)
        for request in requests:
            if request.cancel_requested:
                batch.trace.request_tails.pop(request.id, None)
            else:
                batch.trace.request_tails[request.id] = (tails[0], batch.env.now)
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
        if batch.cancelled:
            break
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
