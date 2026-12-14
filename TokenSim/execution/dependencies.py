"""Schedule one group of dependent rank operations on shared resources."""

from __future__ import annotations

import simpy

from TokenSim.config.protocol.links import AFLinkConfig
from TokenSim.deployment.planning.batching import Microbatch
from TokenSim.deployment.planning.dependencies import OperationGroup
from TokenSim.deployment.planning.nodes import ExecutionNode
from TokenSim.errors import SimulationStateError

from . import communication, compute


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
    for index, node in enumerate(dag.nodes):
        done_event = executor.env.event()
        done_events.append(done_event)
        predecessors = tuple(
            done_events[item] for item in dag.predecessor_indices[index]
        )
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
        tuple(done_events[index] for index in dag.terminal_indices)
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
            yield from communication.run_planned_communication(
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
        yield from compute.run_planned_compute(executor, block, layer_id, step)
    else:
        yield from communication.run_planned_communication(
            executor, block, layer_id, link, step
        )
