"""Execute a scheduler batch on its compiled phase and resources."""

from TokenSim.errors import SimulationStateError


def execute_synchronized(executor, workers, batches, dummies):
    """Share one global MoE shape and one completion time across a DP wave."""
    from .forward import ForwardPass, RankShape

    trace = workers[0].engine.trace_session
    estimates = {}
    token_counts = {
        w.dp_rank: sum(r.query_tokens for r in batches[w.id]) for w in workers
    }
    shapes = {}
    for worker in workers:
        batch = batches[worker.id]
        widths = {r.query_tokens for r in batch}
        context = any(not r.decode_graph_eligible for r in batch)
        dummy_width = dummies[worker.id].query_tokens
        shapes[worker.dp_rank] = RankShape(
            token_counts[worker.dp_rank] if batch else dummy_width,
            (
                (next(iter(widths)) if len(widths) == 1 and not context else None)
                if batch
                else dummy_width
            ),
            context,
            len(batch) if batch else 1,
            token_counts[worker.dp_rank],
            len(batch),
        )
    moe_step = ForwardPass(shapes)
    for worker in workers:
        backend = worker.latency_backend
        if getattr(backend, "ep_enabled", False) and not backend.native_moe:
            # Sample routing exactly once per real owner. Padding and dummy
            # ranks have compute shapes but no valid expert assignments.
            moe_step.histograms[worker.dp_rank] = (
                backend.expert_routing.histogram_for_step(batches[worker.id])
            )
    for worker in workers:
        worker.dp_step_token_counts = token_counts
        if hasattr(worker.latency_backend, "set_moe_step"):
            worker.latency_backend.set_moe_step(moe_step)
    if executor.plan.shared_devices:
        # Dedicated P/D domains can run separate synchronized waves. Their
        # shared ranks must still serialize against the other domain.
        def run_rank(worker):
            requests = batches[worker.id] or [dummies[worker.id]]
            phase = (
                executor.plan.prefill
                if worker.role == "prefill"
                else executor.plan.decode
            )
            estimates[worker.id] = yield from _submit(executor, worker, phase, requests)
            if trace is not None and not batches[worker.id]:
                trace.request_tails.pop(dummies[worker.id].id, None)

        start = executor.env.now
        yield from join(executor.env, [run_rank(worker) for worker in workers])
        return executor.env.now - start, estimates
    for worker in workers:
        batch = batches[worker.id]
        estimates[worker.id] = worker.dynamic_batch(batch or [dummies[worker.id]])
    duration = max(estimates.values())
    if duration <= 0:
        raise SimulationStateError(
            "DP passes need positive modeled duration to advance the busy wave"
        )
    if trace is not None:
        for worker in workers:
            trace.mark_started(worker.id, executor.env.now, duration)
    yield executor.env.timeout(duration)
    if trace is not None:
        for worker in workers:
            trace.finish(worker.id, executor.env.now - duration, duration)
            if not batches[worker.id]:
                trace.request_tails.pop(dummies[worker.id].id, None)
    return duration, estimates


def _forward(executor, worker, requests):
    elapsed = 0.0
    for stage in worker.forward_stages:
        duration = stage.dynamic_batch(requests)
        if duration:
            yield from _occupy(executor, stage, duration)
            elapsed += duration
    return elapsed


def _occupy(executor, stage, duration):
    trace = stage.engine.trace_session
    env = executor.env
    if trace is not None:
        trace.mark_submitted(stage.id)
    request = None
    try:
        if executor.resources is not None:
            resource = executor.resources.compute_slots[stage.id]
            request = resource.request()
            yield request
        if trace is not None:
            trace.mark_started(stage.id, env.now, duration)
        yield env.timeout(duration)
    except BaseException:
        if trace is not None:
            trace.mark_stopped(stage.id, env.now)
        raise
    finally:
        if request is not None:
            if request.triggered:
                resource.release(request)
            else:
                request.cancel()
    if trace is not None:
        trace.finish(stage.id, env.now - duration, duration)


def queued_forward(batch, tails):
    """Schedule the same forward estimate at its physical resource boundaries."""
    from TokenSim.latency.operator_table.forward_capture import ForwardCapture
    from .queues import network_resources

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
                from .expert_service import submit_experts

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


def _submit(executor, worker, phase, requests):
    if phase.whole_forward and (
        executor.costs is None
        or (
            not executor.plan.uses_operations
            and not executor.plan.shared_devices
            and worker.parallel_config.tensor_parallel_size == 1
            and worker.parallel_config.pipeline_parallel_size == 1
            and not worker.parallel_config.enable_expert_parallel
        )
    ):
        return (yield from _forward(executor, worker, requests))
    if executor.runtime_plan is not None:
        iteration = executor.submit(worker.id, requests)
        yield from executor.run_iteration(iteration)
        worker.engine.record_iteration(iteration)
        return iteration.makespan
    from .operations import execute_operations

    return (yield from execute_operations(executor, worker, phase, requests))


def execute_batch(executor, worker, requests):
    plan = executor.plan
    if plan.shared_batch:
        return (yield from _submit(executor, worker, plan.prefill, requests))
    # A phase change only splits a scheduled batch when placement changes.
    # Recovery changes the query shape, never its owner.
    groups = {}
    for request in requests:
        groups.setdefault(request.is_prefill, []).append(request)
    jobs = [
        _submit(executor, worker, plan.prefill if prefill else plan.decode, group)
        for prefill, group in groups.items()
    ]
    if len(jobs) == 1:
        return (yield from jobs[0])
    start = executor.env.now
    if executor.cluster_config.af.communication_timing.native_control_enabled:
        for job in jobs:
            yield from job
    else:
        yield from join(executor.env, jobs)
    return executor.env.now - start


def join(env, jobs):
    """Stop outstanding siblings when one operation fails or the batch is interrupted."""
    yield from wait_all(env, [env.process(job) for job in jobs])


def wait_all(env, processes):
    try:
        yield env.all_of(processes)
    except BaseException:
        for process in processes:
            process.defused = True
            if process.is_alive:
                process.interrupt("batch interrupted")
        for process in processes:
            if not process.triggered:
                try:
                    yield process
                except BaseException:
                    pass
        raise
