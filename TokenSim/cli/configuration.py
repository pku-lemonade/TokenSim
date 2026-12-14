"""Translate command-line values into validated simulation configurations."""

from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path

from TokenSim.config.config import ClusterConfig, ParallelConfig
from TokenSim.config.model_config import ModelSpec
from TokenSim.config.simulation import SimulationConfig
from TokenSim.errors import ConfigurationError


def simulation_config(args, *, default_batching="dynamic"):
    defaults = SimulationConfig()
    names = {"latency_backend_type": "latency_backend"}
    values = {
        field.name: getattr(
            args, names.get(field.name, field.name), getattr(defaults, field.name)
        )
        for field in fields(defaults)
    }
    values["batching"] = values["batching"] or default_batching
    trace = {}
    if getattr(args, "trace_config", None):
        try:
            trace = json.loads(Path(args.trace_config).read_text())
        except (OSError, ValueError) as error:
            raise ConfigurationError(
                f"cannot read trace configuration: {error}"
            ) from error
        if not isinstance(trace, dict):
            raise ConfigurationError("trace configuration must be an object")
    for name in ("mode", "output"):
        value = getattr(args, "trace_" + name, None)
        if value is not None:
            trace[name] = value
    values["trace"] = trace
    values["max_num_batched_tokens"] = max_num_batched_tokens(args)
    values["moe_execution"] = {
        "backend": args.moe_backend,
        "shared_expert_fusion": not args.disable_moe_shared_fusion,
    }
    return SimulationConfig(**values)


def max_num_batched_tokens(args: argparse.Namespace) -> int | None:
    """Per-step token budget of the paged-attention scheduler; ``None`` disables chunking."""
    if not args.chunked_prefill:
        return None
    return args.max_num_batched_tokens


def build_parallel_config(
    args: argparse.Namespace,
    cluster: ClusterConfig | None,
) -> ParallelConfig | None:
    overrides = dict(
        tensor_parallel_size=args.tensor_parallel_size,
        pipeline_parallel_size=args.pipeline_parallel_size,
        data_parallel_size=args.data_parallel_size,
        data_parallel_rank=args.data_parallel_rank,
        data_parallel_size_local=args.data_parallel_size_local,
        enable_expert_parallel=args.enable_expert_parallel,
        expert_parallel_scope=args.expert_parallel_scope,
        expert_parallel_size=args.expert_parallel_size,
        expert_placement_strategy=args.expert_placement_strategy,
        all2all_backend=args.all2all_backend,
    )
    if cluster is None:
        if any(value is not None for value in overrides.values()):
            raise ConfigurationError("set parallelism on each deployment pool")
        return None
    return cluster.effective_parallel_config().override(**overrides)


def validate_moe_parallel_config(
    model: ModelSpec,
    parallel_config: ParallelConfig,
) -> None:
    if parallel_config.enable_expert_parallel and not model.is_moe:
        raise ConfigurationError("enable_expert_parallel requires a MoE model config")
