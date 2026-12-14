"""Executor iteration."""

from __future__ import annotations

import simpy

from TokenSim.deployment.planning.batching import Iteration, Microbatch
from TokenSim.errors import ConfigurationError, SimulationStateError
from TokenSim.execution.window import run_admitted_block

from . import control as protocol
from .preparation import start_step_preparation


def run_iteration(executor, iteration: Iteration):
    executor.native_batches.check()
    executor.layer_barrier.check()
    if any(
        block.token_count > executor.cluster_config.af.af_block_size
        for block in iteration.blocks
    ):
        raise ConfigurationError("AF block exceeds the compiled workspace token budget")
    if iteration.iteration_id in executor.active_iterations:
        raise SimulationStateError(
            f"AF iteration {iteration.iteration_id} is already active"
        )
    native_control = (
        executor.cluster_config.af.communication_timing.native_control_enabled
    )
    if native_control and executor.active_iterations:
        raise SimulationStateError(
            "native control eager mode supports one in-flight iteration"
        )
    if native_control and len(iteration.blocks) > 1:
        raise ConfigurationError(
            "native control eager DP=1 requires one unsplit block per iteration"
        )
    iteration.start_at = executor.env.now
    executor.active_iterations[iteration.iteration_id] = iteration
    executor._step_preparation[iteration.iteration_id] = start_step_preparation(
        executor, iteration
    )
    failure_event = executor.env.event()
    failures: list[BaseException] = []
    done_events = [executor.env.event() for _ in iteration.blocks]
    limit = executor.cluster_config.af.max_inflight_blocks
    slots = None
    if limit:
        if (
            executor.cluster_config.af.max_inflight_scope == "owner"
            and iteration.blocks
        ):
            owner = iteration.blocks[0].placement
            key = (owner.a_domain, owner.a_instance)
            slots = executor.owner_windows.get(key)
            if slots is None:
                slots = executor.owner_windows[key] = simpy.Resource(
                    executor.env, capacity=limit
                )
        else:
            slots = simpy.Resource(executor.env, capacity=limit)
    processes = [
        executor.env.process(
            run_block_guarded(
                executor, block, failure_event, failures, done_event, slots
            )
        )
        for block, done_event in zip(iteration.blocks, done_events)
    ]
    if native_control and iteration.blocks:
        state = {
            "a_ready": executor.env.event(),
            "f_ready": executor.env.event(),
            "a_node": f"i{iteration.iteration_id}:control:payload:transport",
            "f_node": f"i{iteration.iteration_id}:control:decode",
        }
        executor._native_controls[iteration.iteration_id] = state
        if executor.cluster_config.af.communication_timing.native_call_order_enabled:
            protocol.start_native_call_order(executor, iteration.blocks[0], state)
        control_done = executor.env.event()
        done_events.append(control_done)
        processes.append(
            executor.env.process(
                run_control_guarded(
                    executor,
                    iteration.blocks[0],
                    state,
                    failure_event,
                    failures,
                    control_done,
                )
            )
        )
    try:
        if processes:
            completion = executor.env.all_of(done_events)
            signals = [completion, failure_event]
            if executor.native_batches.enabled:
                signals.append(executor.native_batches.failure)
            if executor.layer_barrier.enabled:
                signals.append(executor.layer_barrier.failure)
            yield executor.env.any_of(signals)
            if (
                executor.layer_barrier.enabled
                and executor.layer_barrier.failure.triggered
            ):
                failures.append(executor.layer_barrier.failure.value)
            if (
                executor.native_batches.enabled
                and executor.native_batches.failure.triggered
            ):
                failures.append(executor.native_batches.failure.value)
            if failures:
                for process in processes:
                    if process.is_alive:
                        process.interrupt(
                            f"AF iteration {iteration.iteration_id} failed"
                        )
                yield executor.env.all_of(done_events)
                exc = failures[0]
                if isinstance(exc, SimulationStateError):
                    raise exc
                raise SimulationStateError(
                    f"AF iteration {iteration.iteration_id} failed: {exc}"
                ) from exc
    except simpy.Interrupt:
        executor.layer_barrier.abort("peer iteration failed or cancelled")
        executor.native_batches.abort(f"iteration {iteration.iteration_id} cancelled")
        for process in processes:
            if process.is_alive:
                process.interrupt(f"AF iteration {iteration.iteration_id} cancelled")
        if processes:
            yield executor.env.all_of(done_events)
        raise
    except BaseException as error:
        executor.layer_barrier.abort("peer iteration failed or cancelled")
        executor.native_batches.abort(error)
        raise
    finally:
        state = executor._native_controls.pop(iteration.iteration_id, None)
        receivers = (
            [call["receiver"] for call in state.get("calls", {}).values()]
            if state
            else []
        )
        for receiver in receivers:
            if receiver.is_alive:
                receiver.interrupt("native iteration finished or cancelled")
        if receivers:
            yield executor.env.all_of(receivers)
        executor._fused_combines.pop(iteration.iteration_id, None)
        preparations = executor._step_preparation.pop(iteration.iteration_id, {})
        for process, _ in preparations.values():
            if process.is_alive:
                process.interrupt("AF iteration preparation cancelled")
        if preparations:
            yield executor.env.all_of([process for process, _ in preparations.values()])
        executor.active_iterations.pop(iteration.iteration_id, None)
        executor.native_batches.complete(iteration)
        executor.layer_barrier.complete(iteration)
        executor.transport_effects.cancel_iteration(iteration)
        for key in tuple(executor.active_stages):
            if key[0] == iteration.iteration_id:
                executor.active_stages.pop(key, None)

    iteration.end_at = executor.env.now
    iteration.barrier_wait = {
        block_id: iteration.end_at - completed_at
        for block_id, completed_at in iteration.block_completed_at.items()
    }
    if executor.trace.enabled:
        try:
            if executor.trace.validate_on_completion:
                executor.trace.validate_invariants(iteration.iteration_id)
            executor.trace.complete_iteration(iteration.iteration_id)
        except BaseException as error:
            executor.layer_barrier.abort(error)
            executor.native_batches.abort(error)
            raise
    return iteration


def run_control_guarded(executor, block, state, failure_event, failures, done):
    try:
        yield from protocol.run_native_control(executor, block, state)
    except simpy.Interrupt:
        return
    except BaseException as exc:
        failures.append(exc)
        if not failure_event.triggered:
            failure_event.succeed()
    finally:
        if not done.triggered:
            done.succeed()


def run_block_guarded(
    executor,
    block: Microbatch,
    failure_event: simpy.Event,
    failures: list[BaseException],
    done_event: simpy.Event,
    slots=None,
):
    try:
        control = executor._native_controls.get(block.iteration_id)
        if control is not None:
            yield executor.env.any_of((control["a_ready"], failure_event))
            if failure_event.triggered:
                return
        yield from run_admitted_block(executor, block, slots)
    except simpy.Interrupt:
        return
    except BaseException as exc:
        failures.append(exc)
        if not failure_event.triggered:
            failure_event.succeed()
        return
    finally:
        if not done_event.triggered:
            done_event.succeed()
