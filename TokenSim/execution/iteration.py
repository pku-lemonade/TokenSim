"""Executor iteration."""

from __future__ import annotations

import simpy

from TokenSim.execution import communication as run_communication
from TokenSim.execution import compute as run_compute
from TokenSim.execution import control as run_control
from TokenSim.execution import pipeline as run_pipeline
from TokenSim.execution import services as run_services
from TokenSim.deployment.planning.batching import Microbatch, Iteration
from TokenSim.deployment.planning.dependencies import OperationGroup
from TokenSim.execution.window import run_admitted_block
from TokenSim.deployment.planning.nodes import ExecutionNode
from TokenSim.config.protocol.links import AFLinkConfig
from TokenSim.errors import ConfigurationError, SimulationStateError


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
    executor._step_preparation[iteration.iteration_id] = (
        run_services.start_step_preparation(executor, iteration)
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
            run_control.start_native_call_order(executor, iteration.blocks[0], state)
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
        yield from run_control.run_native_control(executor, block, state)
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


def run_block(executor, block: Microbatch):
    if executor.model is not None:
        from .boundaries import run_model_block

        yield from run_model_block(executor, block)
        return
    link = executor._links[block.link_name]
    for layer_id in range(executor.total_layers):
        handoff = run_pipeline.pipeline_handoff(executor, block, layer_id)
        if handoff is not None:
            yield from run_dag(executor, block, layer_id, link, handoff)
        dag = executor.plan_builder.build_layer(block, layer_id, link)
        executor.transport_effects.register_layer(block, layer_id, dag)
        yield from run_dag(executor, block, layer_id, link, dag)
        executor.transport_effects.release_layer(block, layer_id)
    iteration = executor.active_iterations[block.iteration_id]
    iteration.block_completed_at[block.block_id] = executor.env.now


def run_dag(
    executor,
    block: Microbatch,
    layer_id: int,
    link: AFLinkConfig,
    dag: OperationGroup,
):
    processes: list[simpy.Process] = []
    done_events: list[simpy.Event] = []
    failure_event = executor.env.event()
    failures: list[BaseException] = []
    if hasattr(dag, "predecessor_indices"):
        predecessor_indices = dag.predecessor_indices
        terminal_indices = dag.terminal_indices
    else:
        indices = {node.node_id: i for i, node in enumerate(dag.nodes)}
        predecessor_indices = tuple(
            tuple(indices[p] for p in node.predecessor_ids) for node in dag.nodes
        )
        terminal_indices = tuple(indices[p] for p in dag.terminal_node_ids)
    for index, node in enumerate(dag.nodes):
        done_event = executor.env.event()
        done_events.append(done_event)
        predecessors = tuple(done_events[item] for item in predecessor_indices[index])
        bindings = getattr(node, "input_producer_ids", ())
        subgroup_inputs = None
        if (
            bindings
            and executor.cluster_config.af.transfer_topology_mode == "physical"
            and hasattr(executor.transfer_provider, "communication_plan")
        ):
            events_by_id = dict(zip(node.predecessor_ids, predecessors))
            subgroup_inputs = {
                endpoint: (producer, events_by_id[producer])
                for endpoint, producer in bindings
            }
            data_ids = {producer for _, producer in bindings}
            predecessors = tuple(
                event
                for producer, event in events_by_id.items()
                if producer not in data_ids
            )
        processes.append(
            executor.env.process(
                run_dag_node_guarded(
                    executor,
                    block,
                    layer_id,
                    link,
                    node,
                    predecessors,
                    failure_event,
                    failures,
                    done_event,
                    subgroup_inputs,
                )
            )
        )
    # Tensor-parallel A execution may produce one terminal combine node
    # per rank.  The DAG makespan is defined by the last terminal, so wait
    # for all terminal nodes instead of requiring a single sink.
    terminal_done = executor.env.all_of(
        tuple(done_events[index] for index in terminal_indices)
    )
    try:
        yield executor.env.any_of((terminal_done, failure_event))
        if failures:
            for process in processes:
                if process.is_alive:
                    process.interrupt(
                        f"AF DAG failed at iteration={block.iteration_id}, "
                        f"block={block.block_id}, layer={layer_id}"
                    )
            yield executor.env.all_of(tuple(done_events))
            raise failures[0]
    except simpy.Interrupt:
        for process in processes:
            if process.is_alive:
                process.interrupt("AF model block cancelled")
        yield executor.env.all_of(tuple(done_events))
        raise


def run_dag_node_guarded(
    executor,
    block: Microbatch,
    layer_id: int,
    link: AFLinkConfig,
    node: ExecutionNode,
    predecessors: tuple[simpy.Event, ...],
    failure_event: simpy.Event,
    failures: list[BaseException],
    done_event: simpy.Event,
    subgroup_inputs=None,
):
    try:
        if predecessors:
            predecessor_done = executor.env.all_of(predecessors)
            yield executor.env.any_of((predecessor_done, failure_event))
            if failure_event.triggered:
                return
        if failure_event.triggered:
            return
        if subgroup_inputs is not None:
            yield from run_communication.run_planned_communication(
                executor,
                block,
                layer_id,
                link,
                node,
                input_readiness=(subgroup_inputs, failure_event),
            )
        else:
            yield from run_planned_step(executor, block, layer_id, link, node)
    except simpy.Interrupt:
        return
    except BaseException as exc:
        error = SimulationStateError(
            f"AF DAG node failed for iteration={block.iteration_id}, "
            f"block={block.block_id}, layer={layer_id}, node={node.node_id}: {exc}"
        )
        error.__cause__ = exc
        failures.append(error)
        if not failure_event.triggered:
            failure_event.succeed()
    finally:
        if not done_event.triggered:
            done_event.succeed()


def run_planned_step(
    executor,
    block: Microbatch,
    layer_id: int,
    link: AFLinkConfig,
    step: ExecutionNode,
):
    if step.kind == "compute":
        yield from run_compute.run_planned_compute(executor, block, layer_id, step)
    else:
        yield from run_communication.run_planned_communication(
            executor, block, layer_id, link, step
        )
