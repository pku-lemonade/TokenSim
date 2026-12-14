"""Construct a whole-model AF runtime from catalog models and cluster data."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import simpy

from TokenSim.workload.cohorts import Cohort
from TokenSim.af.runtime.plan import AFRuntimePlan
from TokenSim.af.runtime.compiler import compile_af_runtime_plan
from TokenSim.trace.archive import ArchivedTraceRecorder
from TokenSim.trace.config import TraceConfig
from TokenSim.trace.formats import make_trace_recorder, validate_trace_format
from TokenSim.trace.transient import ValidationTraceRecorder
from TokenSim.config.cluster_config import ClusterConfig
from TokenSim.config.cluster_config import WorkerConfig
from TokenSim.config.model_config import ModelSpec
from TokenSim.errors import ConfigurationError
from TokenSim.hardware import HardwareContext
from TokenSim.hardware.placement import build_topology_placement
from TokenSim.hardware.topology import TopologyPlacement


@dataclass
class AFModelRuntime:
    doc: dict[str, Any]
    hardware: HardwareContext
    model: ModelSpec
    cluster: ClusterConfig
    workers: list[WorkerConfig]
    placement: TopologyPlacement
    plan: AFRuntimePlan


def build_model_runtime(doc, *, hardware, model, block_size=None):
    block_size = block_size or (256 if model.components is not None else 16)
    cluster = ClusterConfig(**doc)
    workers = cluster.workers()
    placement = build_topology_placement(cluster, workers, hardware)
    plan = compile_af_runtime_plan(
        cluster_config=cluster,
        worker_configs=workers,
        model=model,
        hardware=hardware,
        block_size=block_size,
        dtype=model.activation_dtype,
    )
    return AFModelRuntime(doc, hardware, model, cluster, workers, placement, plan)


def simulate_decode(
    config,
    batch,
    context,
    *,
    steps=1,
    trace=True,
    fallback="table_first",
    seed=42,
    trace_config: TraceConfig | None = None,
    trace_output: str | Path | None = None,
    trace_format=None,
):
    """Exact fixed-batch decode; every token advances its own SimPy iteration.

    An optional trace_output prepares the selected format in its directory.
    Call write_trace after simulation to publish the complete file.
    """
    if any(type(value) is not int or value < 1 for value in (batch, context, steps)):
        raise ValueError("batch, context and steps must be positive")
    if trace_config is not None and not isinstance(trace_config, TraceConfig):
        raise ConfigurationError("trace_config must be a TraceConfig")
    if trace_output is not None and not isinstance(trace_output, (str, Path)):
        raise ConfigurationError("trace_output must be a path")
    options = trace_config or TraceConfig(mode="full" if trace else "off")
    trace_format = trace_format or options.format
    trace_output = trace_output or options.output
    validate_trace_format(trace_format, require_dependency=options.mode == "full")
    if trace is False and options.enabled:
        raise ConfigurationError("trace=False conflicts with an enabled trace_config")
    if (
        config.cluster.af.execution_protocol == "vllm_afd"
        and config.cluster.af_domains[0].parallel.data_parallel_size > 1
    ):
        raise ConfigurationError(
            "fixed-batch native decode requires one A replica; "
            "multi-A vllm_afd must submit every peer through the cohort or executor"
        )
    peak_context = context + steps
    if peak_context > config.model.max_position_embeddings:
        raise ConfigurationError("fixed-batch decode exceeds the model context limit")
    env = simpy.Environment()
    if options.mode == "validate":
        recorder = ValidationTraceRecorder()
    elif options.mode == "full" and trace_output is not None:
        recorder = make_trace_recorder(Path(trace_output).parent, options, trace_format)
    else:
        recorder = ArchivedTraceRecorder(options.enabled)
    recorder.validate_on_completion = options.validate
    recorder.trace_config = trace_config
    recorder.trace_format = trace_format
    try:
        workload = Cohort(env, config, seed=seed, fallback=fallback, recorder=recorder)
        owner = next(iter(config.plan.request_owners))
        # The fixed-case context includes the query token of the initial step.
        try:
            requests = [
                workload.admit(
                    i,
                    owner.dp_rank,
                    maximum_context=peak_context,
                    current_context=context - 1,
                )
                for i in range(batch)
            ]
        except ConfigurationError as error:
            raise ConfigurationError(
                f"fixed-batch decode KV does not fit: {error}"
            ) from error
        rows = []
        for step in range(steps):
            # Fixed cases measure device execution independently of graph launches.
            process = env.process(
                workload.forward(requests, include_host_submission=False)
            )
            env.run()
            iteration = process.value
            rows.append(
                dict(
                    iteration_id=iteration.iteration_id,
                    batch_size=batch,
                    context_len=context + step,
                    makespan_us=iteration.makespan * 1e6,
                )
            )
        for request in requests:
            workload.release(request)
    except BaseException:
        recorder.close()
        raise
    executor = workload.executor
    return executor, rows, executor.compute_provider, executor.transfer_provider
