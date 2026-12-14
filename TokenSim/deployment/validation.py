"""Check serving layouts and required cost sources before creating any processes."""

from collections import defaultdict

from TokenSim.config.serving_domains import resolve_worker_config
from TokenSim.errors import ConfigurationError


def validate_layouts(plan, model, parallel, config, kv_transfer):
    if parallel.enable_expert_parallel and not model.is_moe:
        raise ConfigurationError("enable_expert_parallel requires a MoE model config")
    if plan.rank_layout and config.kv_cache_memory_bytes is not None:
        raise ConfigurationError(
            "Physical KV byte budget requires ordinary serving workers"
        )
    if (
        plan.deployment.cluster is None
        and plan.disaggregated
        and kv_transfer.kv_connector in {"NoopConnector", "P2PConnector"}
        and config.batching != "paged-attn"
    ):
        raise ConfigurationError("Endpoint P/D transport requires paged-attn")
    for worker in plan.workers:
        if worker.rank_info is None:
            continue
        effective = worker.parallel_config or parallel
        settings = resolve_worker_config(config, worker.simulation_overrides)
        if effective.enable_expert_parallel and not model.is_moe:
            raise ConfigurationError(
                f"worker group {worker.name} enables expert parallelism on a dense model"
            )
        if settings.prefill_schedule_interval > 1 and (
            not settings.dp_lockstep
            or effective.data_parallel_size <= 1
            or settings.batching != "paged-attn"
        ):
            raise ConfigurationError(
                f"worker group {worker.name}: prefill_schedule_interval requires "
                "paged-attn and multiple synchronized DP ranks"
            )
        if effective.pipeline_parallel_size > 1:
            if plan.rank_layout is not None:
                raise ConfigurationError(
                    "The ordinary worker layout in an AF cluster requires PP1; "
                    "configure AF pipeline stages on their AF execution domains"
                )
            connector = worker.kv_transfer or kv_transfer
            mapped = plan.deployment.cluster is None and plan.disaggregated
            hybrid = worker.role in {None, "hybrid"} and {
                "prefill",
                "decode_full",
            }.issubset(worker.capabilities)
            supported = (
                mapped
                and connector.kv_connector in {"NoopConnector", "P2PConnector"}
                or hybrid
                and connector.kv_connector == "NoopConnector"
            )
            if settings.dp_lockstep or model.components is not None or not supported:
                raise ConfigurationError(
                    "Ordinary PP requires hybrid workers or mapped P/D, uniform KV without offload, "
                    "and independent DP steps"
                )


def _required_tables(plan, phase, phase_name, step, config):
    from .tensors import REDUCE

    b = step.binding
    name = step.name
    pool = plan.deployment.pools[b.pool]
    modules = plan.model.operator_modules
    if name == "attention_kernel":
        if config.attention_backend == "module":
            yield modules.get("attention", {}).get("table")
        else:
            yield (
                "context_attention"
                if phase_name == "prefill"
                else "generation_attention"
            )
            if plan.model.components:
                yield "grouped_gemm"
    elif name == "routed_experts" and (phase.whole_forward or step.fused_experts):
        if config.moe_execution.native:
            yield config.moe_execution.table or modules.get("moe", {}).get("table")
        else:
            yield "moe"
            if pool.ep > 1 and phase.whole_forward:
                yield "ep_all2all"
    elif name.endswith("_proj") or name in {
        "router",
        "lm_head",
        "routed_experts",
        "shared_experts",
    }:
        if name not in {"qkv_proj", "o_proj"} or config.attention_backend != "module":
            yield "gemm"
    else:
        yield "elementwise"
        if name == "attention_norm" and config.mhc_backend == "module":
            yield modules.get("mhc", {}).get("table")
    if pool.tp > 1 and (
        name in REDUCE or name == "lm_head" or (b.experts and pool.ep == 1)
    ):
        yield "collective"


def validate_tables(plan, hardware, config):
    """Check required operator families. Concrete shape keys depend on admissions."""
    if (
        config.latency_backend_type == "analytical"
        or config.latency_fallback != "table_only"
    ):
        return
    required = defaultdict(dict)
    for phase_name, phase in (("prefill", plan.prefill), ("decode", plan.decode)):
        if plan.rank_layout is not None and phase_name == "decode":
            continue
        for steps in phase.steps:
            for step in steps:
                b = step.binding
                for table in _required_tables(plan, phase, phase_name, step, config):
                    for device in b.devices:
                        required[plan.worker_ids[device]].setdefault(
                            table, (b.rule.selector, step.name)
                        )
    for worker_id, tables in required.items():
        worker = plan.workers[worker_id]
        device = hardware.device(worker.hardware)
        package = hardware.operator_package(
            device.device_id, worker.operator_backend or config.operator_backend
        )
        for table, (rule, op) in tables.items():
            if package is None or not package.tables.get(table):
                raise ConfigurationError(
                    f"table_only requires {table or 'a module table binding'} on {device.device_id} for {rule} ({op})"
                )
