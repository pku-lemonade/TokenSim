"""Translate CLI inputs and overrides for the single simulation entry point."""

from dataclasses import replace
from pathlib import Path

from TokenSim.config.config import KVTransferConfig
from TokenSim.config.router_config import load_router_mapping
from TokenSim.deployment import Deployment
from TokenSim.errors import ConfigurationError
from TokenSim.hardware import HardwareContext
from TokenSim.simulation import Simulation
from TokenSim.workload.spec import Workload

from .configuration import build_parallel_config, simulation_config

ROOT = Path(__file__).resolve().parents[2]


def _model(args, hardware):
    model = hardware.models.resolve(args.model)
    overrides = {}
    for field, argument in (
        ("distribution", "moe_routing_distribution"),
        ("hot_expert_fraction", "moe_hot_expert_fraction"),
    ):
        value = getattr(args, argument)
        if value is not None:
            overrides[field] = value
    if args.moe_hot_experts is not None:
        try:
            overrides["hot_experts"] = [
                int(item) for item in args.moe_hot_experts.split(",") if item.strip()
            ]
        except ValueError as error:
            raise ConfigurationError(
                "moe_hot_experts must contain integer expert IDs"
            ) from error
    if overrides:
        if not model.is_moe:
            raise ConfigurationError("MoE routing overrides require a MoE model")
        routing = replace(model.moe.routing, **overrides)
        model = replace(model, moe=replace(model.moe, routing=routing))
    return model


def main(
    args,
    preloaded_agentx_traces=None,
    *,
    af_compute_provider=None,
    af_transfer_provider=None,
    af_dtype=None,
):
    deployment = Deployment.load(args.cluster)
    config = simulation_config(
        args,
        default_batching="dynamic" if deployment.cluster is not None else "paged-attn",
    )
    hardware = HardwareContext.load(args.data_root)
    model = _model(args, hardware)
    if args.router_mapping_path:
        config = replace(
            config, router_mapping=load_router_mapping(args.router_mapping_path)
        )
    parallel = build_parallel_config(args, deployment.cluster)

    results_path = (
        Path(args.results_path)
        if args.results_path
        else (ROOT if (ROOT / "data").is_dir() else Path.cwd())
        / "results"
        / model.model_id
        / Path(args.cluster).parent.name
        / Path(args.cluster).stem
    )
    simulation = Simulation(
        model=model,
        deployment=deployment,
        hardware=hardware,
        workload=Workload.from_args(args),
        results_path=results_path,
        config=config,
        sim_time=args.sim_time,
        parallel=parallel,
        kv_transfer=(
            KVTransferConfig.from_file(args.kv_transfer_config)
            if args.kv_transfer_config
            else None
        ),
    )
    return simulation.execute(
        preloaded_agentx_traces=preloaded_agentx_traces,
        compute_provider=(
            af_compute_provider
            if af_compute_provider is not None
            else getattr(args, "af_compute_provider", None)
        ),
        transfer_provider=(
            af_transfer_provider
            if af_transfer_provider is not None
            else getattr(args, "af_transfer_provider", None)
        ),
        dtype=af_dtype if af_dtype is not None else getattr(args, "af_dtype", None),
        verbose=args.verbose,
        program_id=args.program_id,
        print_summary=True,
    )
