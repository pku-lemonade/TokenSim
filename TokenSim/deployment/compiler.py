"""Resolve pool ownership once and bind it to the physical worker inventory."""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Mapping, TYPE_CHECKING

from TokenSim.config.cache_config import CacheConfig, local_kv_heads, stage_layer_count
from TokenSim.config.validation import integer
from TokenSim.config.cluster_config import (
    ClusterConfig,
    WorkerConfig,
    WorkerGroupConfig,
)
from TokenSim.config.simulation import SimulationConfig
from TokenSim.errors import ConfigurationError
from TokenSim.hardware import HardwareContext
from TokenSim.hardware.placement import build_topology_placement
from TokenSim.hardware.topology import TopologyPlacement
from TokenSim.model import ModelSpec
from TokenSim.parallel import RankGroups, parallel_groups
from .definition import Batching, Deployment
from .tensors import (
    Budget,
    Copy,
    Instruction,
    activation_transfers,
    instructions,
)
from .placement import Placement, LayerBindings, physical_layers
from .capacity import compile_capacity
from .validation import validate_layouts, validate_tables

if TYPE_CHECKING:
    from .layout.plan import RankLayout


@dataclass(frozen=True, slots=True)
class PhasePlan:
    layers: LayerBindings
    owner: str
    kv_pools: frozenset[str]
    # A complete, symmetric placement can reuse the full forward cost estimate.
    whole_forward: bool
    steps: tuple[tuple[Instruction, ...], ...]


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    model: ModelSpec
    deployment: Deployment
    placement: Placement
    cluster: ClusterConfig
    workers: tuple[WorkerConfig, ...]
    topology: TopologyPlacement
    rank_layout: RankLayout | None
    worker_ids: Mapping[int, int]
    groups: Mapping[int, RankGroups]
    prefill: PhasePlan
    decode: PhasePlan
    budgets: Mapping[int, Budget]
    page_limits: Mapping[tuple[str, int], int]
    cache_configs: Mapping[int, CacheConfig]
    shared_batch: bool
    local_handoff: bool
    batching: Mapping[str, Batching]
    queued: bool

    def physical_group(self, logical):
        if self.deployment.cluster is not None:
            return logical
        return tuple(self.worker_ids[self.topology.device_index(w)] for w in logical)

    def worker_group(self, binding, replica):
        pool = self.deployment.pools[binding.pool]
        if binding.experts and pool.ep > 1:
            group = pool.parallel.expert_parallel_group(replica, 0)
            return (self.worker_ids[binding.devices[group]],)
        start = replica * pool.tp
        return tuple(
            self.worker_ids[d] for d in binding.devices[start : start + pool.tp]
        )

    def transfers(
        self,
        phase,
        layer,
        source,
        target,
        *,
        rows=1,
        expert=None,
        source_replica=0,
        target_replica=0,
    ) -> tuple[Copy, ...]:
        """Inspect the physical copies for one intra-layer activation dependency.

        Rows count actual input rows on this edge after routing or logit selection.
        Protocol deployments express transport through their rank layout.
        """
        if self.rank_layout is not None:
            raise ConfigurationError(
                "inspect the protocol's configured rank layout and links"
            )
        rows = integer(rows, "rows", minimum=1)
        self.placement.layer(phase, layer)
        steps = (self.prefill if phase == "prefill" else self.decode).steps[layer]

        def resolve(name, replica):
            binding = self.placement.lookup(
                phase, layer, name, expert if name == "routed_experts" else None
            )
            if integer(replica, "replica") >= self.deployment.pools[binding.pool].dp:
                raise ConfigurationError(
                    f"replica {replica} outside pool {binding.pool!r}"
                )
            index = next(
                i
                for i, step in enumerate(steps)
                if name in step.outputs
                and (
                    not binding.experts
                    or expert is None
                    or expert in step.binding.experts
                )
            )
            return index, self.worker_group(binding, replica)

        src, senders = resolve(source, source_replica)
        dst, receivers = resolve(target, target_replica)
        if (
            src == dst
            and steps[src].fused_experts
            and source in self.placement.lookup(phase, layer, target).operation.inputs
        ):
            return ()
        if src not in steps[dst].parents:
            raise ConfigurationError(
                f"{source} is not an input to {target} at layer {layer}"
            )
        producer = steps[src]
        return activation_transfers(
            self.model,
            layer,
            senders,
            receivers,
            producer.name,
            steps[dst].consumer,
            producer.width,
            rows,
        )

    @property
    def shared_devices(self):
        return len(self.worker_ids) < len(self.workers)

    @property
    def disaggregated(self):
        return self.prefill.owner != self.decode.owner

    @property
    def uses_operations(self):
        return not (self.prefill.whole_forward and self.decode.whole_forward)


def _phase(layers, deployment):
    pools = deployment.pools
    if not layers:
        raise ConfigurationError(
            "serving requires placement for both prefill and decode"
        )
    owner = next(b.pool for b in layers[0] if b.operation.kv is not None)
    single = all(b.pool == owner for group in layers for b in group)
    pool = pools[owner]

    balanced = tuple(
        stage_layer_count(len(layers), pool.pp, stage) for stage in range(pool.pp)
    )
    whole = single and pool.layer_counts in (None, balanced)
    if deployment.cluster is None and pool.tp > 1:
        whole = whole and all(
            len(
                {
                    deployment.hardware.device_at(d)
                    for d in pool.devices[i : i + pool.tp]
                }
            )
            == 1
            for i in range(0, len(pool.devices), pool.tp)
        )
    templates = {}
    for layer in layers:
        if id(layer) not in templates:
            templates[id(layer)] = instructions(layer)
    return PhasePlan(
        layers,
        owner,
        frozenset(b.pool for group in layers for b in group if b.operation.kv),
        whole,
        tuple(templates[id(layer)] for layer in layers),
    )


def _inventory(deployment, prefill, decode, hardware):
    """Assign scheduling ranks and give each physical device one worker ID."""
    spec = deployment.hardware
    prompt = deployment.pools[prefill.owner]
    token = deployment.pools[decode.owner]
    network = spec.network
    if not network:
        if spec.topology:
            network = hardware.topology(spec.topology).levels[-1].link
        else:
            device = hardware.device(spec.device_at(0))
            network = device.scale_up_link or device.host_link
    hardware.link(network)

    groups = []
    used = set()

    def bind(pool, role, *, shared=False):
        indices = list(pool.devices)
        used.update(indices)
        groups.append(
            WorkerGroupConfig(
                name=pool.name,
                role=role,
                num_workers=len(indices),
                hardware=[spec.device_at(i) for i in indices],
                device_indices=indices,
                parallel_config=None if shared else pool.parallel,
            )
        )

    same = prompt.name == token.name
    if same:
        bind(prompt, "hybrid", shared=True)
    else:
        bind(prompt, "prefill")
        bind(token, "decode")
    others = sorted(
        {i for pool in deployment.pools.values() for i in pool.devices} - used
    )
    if others:
        groups.append(
            WorkerGroupConfig(
                name=(
                    "compute"
                    if "compute" not in (prompt.name, token.name)
                    else "auxiliary"
                ),
                capabilities=("compute",),
                num_workers=len(others),
                hardware=[spec.device_at(i) for i in others],
                device_indices=others,
            )
        )
    return ClusterConfig(
        num_workers=sum(g.num_workers for g in groups),
        networks={"net1": network},
        topology=spec.topology,
        worker_groups=groups,
        parallel_config=prompt.parallel if same else None,
    )


def bind_devices(
    model, cluster, hardware, config, parallel=None, dtype=None, *, allow_shared=False
):
    """Resolve physical ranks once for both serving and resident decode."""
    workers = tuple(cluster.workers(parallel))
    topology = build_topology_placement(
        cluster, workers, hardware, allow_shared=allow_shared
    )
    for worker in workers:
        hardware.device(worker.hardware)
    layout = None
    if cluster.af.enabled:
        from .layout.compiler import compile_rank_layout

        layout = compile_rank_layout(
            cluster_config=cluster,
            worker_configs=workers,
            model=model,
            hardware=hardware,
            block_size=config.block_size,
            dtype=dtype or model.activation_dtype,
            usable_memory_fraction=config.gpu_memory_utilization,
        )
    return workers, topology, layout


def compile_plan(
    model: ModelSpec,
    deployment: Deployment,
    *,
    hardware: HardwareContext | None = None,
    config: SimulationConfig | None = None,
    parallel=None,
    dtype: str | None = None,
    kv_transfer=None,
) -> ExecutionPlan:
    """Compile static bindings. Replica choice and routing stay dynamic."""
    hardware = hardware or HardwareContext.load()
    config = config or SimulationConfig(batching="paged-attn")
    original_cluster = deployment.cluster
    if original_cluster is None and parallel is not None:
        raise ConfigurationError("set parallelism on each deployment pool")
    if original_cluster is not None and original_cluster.af.enabled:
        if config.dp_lockstep:
            raise ConfigurationError("dp_lockstep cannot be combined with AF execution")
        if config.runtime_memory_profile is not None:
            raise ConfigurationError(
                "runtime memory profiles currently require ordinary workers"
            )
    if (
        original_cluster is not None
        and parallel is not None
        and parallel != original_cluster.effective_parallel_config()
    ):
        effective = replace(original_cluster, parallel_config=parallel)
        deployment = Deployment.from_cluster(effective)
    resolved = deployment.resolve(model)
    if (
        not resolved.prefill
        and original_cluster is not None
        and original_cluster.af.enabled
    ):
        raise ConfigurationError(
            "AF serving requires a complete-model worker with 'prefill' capability"
        )
    prompt, token = physical_layers(deployment, resolved)
    prefill = _phase(prompt, deployment)
    decode = _phase(token, deployment)
    shared_batch = prefill.owner == decode.owner and all(
        len(p) == len(d)
        and all(
            (a.pool, a.experts, a.devices) == (b.pool, b.experts, b.devices)
            for a, b in zip(p, d)
        )
        for p, d in zip(prompt, token)
    )
    local_handoff = (
        not shared_batch
        and prefill.owner == decode.owner
        and any(
            next(b.devices for b in p if b.operation.kv)
            != next(b.devices for b in d if b.operation.kv)
            for p, d in zip(prompt, token)
        )
    )
    cluster = original_cluster or _inventory(deployment, prefill, decode, hardware)
    workers, topology, layout = bind_devices(
        model,
        cluster,
        hardware,
        config,
        parallel,
        dtype,
        allow_shared=original_cluster is None,
    )
    ids = {}
    for i, worker in enumerate(workers):
        ids.setdefault(i if original_cluster is not None else worker.device_index, i)
    if len(ids) < len(workers) and (model.components or model.attention_type == "mla"):
        raise ConfigurationError("overlapping scheduler pools require uniform paged KV")
    effective = cluster.effective_parallel_config(parallel)
    connector = cluster.effective_kv_transfer(kv_transfer)
    pools = deployment.pools
    policies = {name: p.batching for name, p in pools.items() if p.batching}
    for phase in (prefill, decode):
        for layer in phase.layers:
            for b in layer:
                if (
                    b.pool not in phase.kv_pools
                    and pools[b.pool].dp < pools[phase.owner].dp
                ):
                    policies.setdefault(b.pool, Batching())
    shared_experts = (
        layout is None
        and not config.dp_lockstep
        and any(p.ep > p.tp for p in pools.values())
    )
    queued = shared_experts or (
        original_cluster is None
        and (
            prefill.owner != decode.owner
            or not (prefill.whole_forward and decode.whole_forward)
        )
    )
    empty = MappingProxyType({})
    plan = ExecutionPlan(
        model,
        deployment,
        resolved,
        cluster,
        workers,
        topology,
        layout,
        MappingProxyType(ids),
        MappingProxyType(parallel_groups(workers, effective, layout)),
        prefill,
        decode,
        budgets=empty,
        page_limits=empty,
        cache_configs=empty,
        shared_batch=shared_batch,
        local_handoff=local_handoff,
        batching=MappingProxyType(policies),
        queued=queued,
    )
    if deployment.cluster is None:
        _validate_operations(plan, model, config)
    validate_layouts(plan, model, effective, config, connector)
    validate_tables(plan, hardware, config)
    return compile_capacity(plan, hardware, config, effective, connector)


def _validate_operations(plan, model, config):
    for name, pool in plan.deployment.pools.items():
        if pool.ep > 1 and not model.is_moe:
            raise ConfigurationError(f"pool {name!r} uses experts on a dense model")
    for phase in (plan.prefill, plan.decode):
        for index, bindings in enumerate(phase.layers):
            for b in bindings:
                pool = plan.deployment.pools[b.pool]
                if b.operation.name in ("qkv_proj", "attention_kernel", "o_proj"):
                    if b.operation.name != "o_proj" and model.attention_type != "mla":
                        local_kv_heads(
                            model.attention_geometry(index).num_key_value_heads, pool.tp
                        )
                    if model.num_attention_heads % pool.tp:
                        raise ConfigurationError(
                            f"{b.rule.selector} layer {index} attention heads must divide across TP ranks"
                        )
                    if (
                        b.operation.kv
                        and pool.dp != plan.deployment.pools[phase.owner].dp
                    ):
                        raise ConfigurationError(
                            f"{b.rule.selector} layer {index} KV owners require matching replica counts"
                        )
    if plan.uses_operations:
        if config.dp_lockstep:
            raise ConfigurationError(
                "operation queues require independent replica scheduling"
            )
        if model.components or model.attention_type == "mla":
            raise ConfigurationError(
                "split fused attention requires a supported module decomposition"
            )
        if config.moe_execution.backend != "generic":
            raise ConfigurationError(
                "split expert operations require an unfused cost source"
            )
