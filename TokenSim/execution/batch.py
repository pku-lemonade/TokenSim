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
        worker.dp_step_token_counts = token_counts
        if hasattr(worker.latency_backend, "set_moe_step"):
            worker.latency_backend.set_moe_step(moe_step)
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
        if getattr(executor, "costs", None) is not None:
            keys = tuple(
                f"worker:{i}"
                for i in (stage.parallel_communicator.tp_group() or (stage.id,))
            )
            ready, start, end = yield from executor.queue.run(
                keys,
                duration,
                (next(executor.submissions),),
                on_start=(
                    (
                        lambda ready, started: trace.mark_started(
                            stage.id, started, duration
                        )
                    )
                    if trace
                    else None
                ),
            )
            if trace is not None:
                trace.finish(stage.id, start, duration)
            return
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


def _submit(executor, worker, phase, requests):
    if phase.whole_forward and not (
        phase is executor.plan.decode and executor.plan.local_handoff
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
    if not plan.uses_operations:
        return (yield from _forward(executor, worker, requests))
    groups = {}
    for request in requests:
        groups.setdefault((request.is_prefill, request.needs_recompute), []).append(
            request
        )
    jobs = [
        _submit(executor, worker, plan.prefill if prefill else plan.decode, group)
        for (prefill, _), group in groups.items()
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
