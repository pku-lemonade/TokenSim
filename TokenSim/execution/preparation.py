"""Prepare host work and control inputs before dispatching a step."""

from __future__ import annotations

from types import SimpleNamespace

import simpy

from . import control as protocol
from .services import host_cost_us, run_communication_host_stage


def start_step_preparation(executor, iteration):
    """One independent host preparation per participating worker/iteration."""
    timing = executor.cluster_config.af.communication_timing
    preparations = {}
    a_cost = host_cost_us(
        executor, "a_step_prepare_us", tokens=len(iteration.request_ids)
    )
    f_cost = host_cost_us(
        executor, "f_step_prepare_us", tokens=len(iteration.request_ids)
    )
    schedule_cost = host_cost_us(
        executor, "engine_step_schedule_us", tokens=len(iteration.request_ids)
    )
    input_operations = tuple(
        name
        for name in ("a_input_prepare", "a_attention_metadata")
        if executor.operation_profile is not None
        and name in executor.operation_profile.document["operations"]
    )
    input_operation = bool(input_operations)
    if input_operation:
        a_cost = sum(
            executor.operation_profile.document["operations"][name]["fixed_us"]
            for name in input_operations
        )
    if not timing.enabled or not (a_cost or f_cost or input_operation or schedule_cost):
        return preparations
    for block in iteration.blocks:
        for domain, instance, duration, field in (
            (
                block.placement.a_domain,
                block.placement.a_instance,
                a_cost,
                "a_step_prepare_us",
            ),
            (
                block.placement.f_domain,
                block.placement.f_instance,
                f_cost,
                "f_step_prepare_us",
            ),
        ):
            if not duration and not (
                (input_operation or schedule_cost) and field == "a_step_prepare_us"
            ):
                continue
            for binding in executor.runtime_plan.bindings_for_instance(
                domain, instance
            ):
                identity = binding.physical_identity
                if identity in preparations:
                    continue
                node_id = f"i{iteration.iteration_id}:prepare:{identity}"
                if (input_operation or schedule_cost) and field == "a_step_prepare_us":
                    process = executor.env.process(
                        run_a_step_preparation(
                            executor, block, identity, node_id, duration
                        )
                    )
                    preparations[identity] = (process, node_id)
                    continue
                step = SimpleNamespace(
                    operation="step_prepare",
                    direction=None,
                    logical_stage_id=None,
                    leg_id=None,
                    source_domain=domain,
                    target_domain=domain,
                    layer_type=None,
                )
                process = executor.env.process(
                    run_preparation_stage(
                        executor,
                        block,
                        -1,
                        step,
                        node_id,
                        (),
                        (identity,),
                        duration / 1e6,
                        "host_prepare",
                        details={
                            "cost_field": field,
                            "cost_scope": "per_step_per_worker",
                            "calibrated": False,
                        },
                    )
                )
                preparations[identity] = (process, node_id)
    return preparations


def run_a_step_preparation(executor, block, identity, node_id, duration):
    try:
        predecessors = ()
        schedule = host_cost_us(executor, "engine_step_schedule_us", block)
        if schedule:
            scheduled = node_id + ":schedule"
            template = protocol.control_nodes(executor, block)[0]
            yield from run_communication_host_stage(
                executor,
                block,
                -1,
                template,
                scheduled,
                (),
                (identity,),
                schedule / 1e6,
                "host_prepare",
                details={
                    "cost_field": "engine_step_schedule_us",
                    "cost_scope": "per_step_per_worker",
                },
            )
            predecessors = (scheduled,)
        if executor.operation_profile is not None and any(
            n in executor.operation_profile.document["operations"]
            for n in ("a_input_prepare", "a_attention_metadata")
        ):
            yield from run_input_preparation(
                executor, block, identity, node_id, predecessors
            )
        else:
            yield from run_communication_host_stage(
                executor,
                block,
                -1,
                protocol.control_nodes(executor, block)[0],
                node_id,
                predecessors,
                (identity,),
                duration / 1e6,
                "host_prepare",
                details={
                    "cost_field": "a_step_prepare_us",
                    "cost_scope": "per_step_per_worker",
                },
            )
    except simpy.Interrupt:
        return


def run_input_preparation(executor, block, identity, node_id, predecessors=()):
    try:
        names = [
            name
            for name in ("a_input_prepare", "a_attention_metadata")
            if name in executor.operation_profile.document["operations"]
        ]
        for index, name in enumerate(names):
            completed = yield from protocol.control_stage(
                executor,
                block,
                protocol.control_nodes(executor, block)[0],
                name,
                predecessors,
                identity,
                0,
                device=True,
                node_id=(node_id if index == len(names) - 1 else node_id + ":" + name),
            )
            predecessors = (completed,)
    except simpy.Interrupt:
        return


def run_preparation_stage(executor, *args, **kwargs):
    try:
        yield from run_communication_host_stage(executor, *args, **kwargs)
    except simpy.Interrupt:
        return
