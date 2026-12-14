"""Run a fixed batch of decode steps and publish its optional trace."""

from collections.abc import Mapping
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from TokenSim.execution.resident import simulate_decode
from TokenSim.config.validation import integer
from TokenSim.errors import ConfigurationError
from TokenSim.operator_data.lookup import FALLBACK_POLICIES
from TokenSim.trace.config import TraceConfig
from TokenSim.trace.formats import TRACE_SUFFIXES, validate_trace_format, write_trace


def run_fixed_batch(
    runtime,
    batch_size,
    context_len,
    *,
    output: str | Path,
    steps=1,
    seed=42,
    fallback="table_first",
    trace_config: TraceConfig | Mapping | None = None,
    trace_format: str | None = None,
    profile_metadata=None,
):
    """Return timing rows and a summary for one compiled model and deployment."""
    batch_size = integer(batch_size, "batch_size", minimum=1)
    context_len = integer(context_len, "context_len", minimum=1)
    steps = integer(steps, "steps", minimum=1)
    seed = integer(seed, "seed")
    if fallback not in FALLBACK_POLICIES:
        raise ConfigurationError(f"unsupported fallback policy {fallback!r}")
    if trace_config is None:
        trace_config = TraceConfig(mode="full")
    elif isinstance(trace_config, Mapping):
        trace_config = TraceConfig.from_mapping({"mode": "full", **trace_config})
    elif not isinstance(trace_config, TraceConfig):
        raise ConfigurationError("trace configuration must be an object")
    trace_format = validate_trace_format(
        trace_config.format if trace_format is None else trace_format,
        require_dependency=trace_config.mode == "full",
    )
    if trace_config.output is not None:
        raise ConfigurationError(
            "fixed-batch traces use the output directory and a per-batch filename"
        )
    trace_config = replace(trace_config, format=trace_format)
    path = None
    if trace_config.mode == "full":
        name = f"decode-layers{runtime.plan.total_layers}-b{batch_size}.trace"
        path = Path(output) / (name + TRACE_SUFFIXES[trace_format])
    executor, iterations, compute, transfer = simulate_decode(
        runtime,
        batch_size,
        context_len,
        steps=steps,
        seed=seed,
        fallback=fallback,
        trace_output=path,
        trace_config=trace_config,
        trace_format=trace_format,
    )
    with closing(executor.trace) as trace:
        if path is not None:
            write_trace(
                path,
                trace.events,
                profile_metadata,
                trace_config=trace_config,
                trace_format=trace_format,
            )
        step_us = sum(row["makespan_us"] for row in iterations) / steps
        return dict(
            summary=dict(
                batch_size=batch_size,
                context_len=context_len,
                steps=steps,
                avg_step_us=step_us,
                tokens_per_s=batch_size / (step_us / 1e6),
                tokens_per_s_per_user=1e6 / step_us,
                profile=path.name if path is not None else None,
                operator_stats=compute.stats_dict(),
                transfer=transfer.describe(),
            ),
            iterations=iterations,
            trace_config=trace_config.describe(),
            trace_format=trace_format,
        )
