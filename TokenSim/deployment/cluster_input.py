"""Translate existing cluster assignments into operation placement rules."""

from __future__ import annotations

from TokenSim.config.cluster_config import ClusterConfig
from TokenSim.errors import ConfigurationError
from .definition import Deployment, Hardware, Pool
from .selectors import Rule


def _complete_pool(cluster, workers, name, indices):
    selected = [workers[i] for i in indices]
    worker = selected[0]
    layout = worker.parallel_config or cluster.effective_parallel_config()
    if any(
        (w.parallel_config or cluster.effective_parallel_config()) != layout
        for w in selected
    ):
        raise ConfigurationError(f"{name} has incompatible parallel layouts")
    return Pool(
        name,
        tuple(indices),
        tp=layout.tensor_parallel_size,
        pp=layout.pipeline_parallel_size,
        dp=layout.data_parallel_size if layout.world_size > 1 else len(indices),
        ep=layout.expert_parallel_group_size,
        parallel=layout if layout.world_size == len(indices) else None,
        simulation_overrides=worker.simulation_overrides,
        kv_transfer=worker.kv_transfer,
        expert_placement_strategy=layout.expert_placement_strategy,
    )


def _domain_pool(domain, devices):
    layout = domain.parallel
    mappings = sorted(
        (
            mapping
            for instance in domain.logical_instances
            for mapping in instance.rank_mapping
        ),
        key=lambda item: item.domain_rank,
    )
    return Pool(
        name=domain.name,
        devices=tuple(devices[item.physical_worker.identity] for item in mappings),
        tp=layout.tensor_parallel_size,
        pp=layout.pipeline_parallel_size,
        dp=layout.data_parallel_size,
        ep=layout.expert_parallel_size,
        layer_counts=layout.pipeline_layer_counts,
        parallel=layout,
        expert_parallel=domain.expert_parallel,
        expert_ranks=tuple(item.ep_rank for item in mappings),
        expert_placement_strategy=layout.expert_placement_strategy,
    )


def normalize(cluster: ClusterConfig) -> Deployment:
    """Keep physical worker IDs distinct from network topology slot numbers."""
    workers = cluster.workers()
    if not workers:
        raise ConfigurationError("a deployment requires at least one worker")
    device_types = tuple(w.hardware for w in workers)
    networks = {w.nettype for w in workers}
    hardware = Hardware(
        device=device_types[0] if len(set(device_types)) == 1 else device_types,
        count=len(workers),
        topology=cluster.topology,
        network=next(iter(networks)) if len(networks) == 1 else None,
    )
    pools, rules = {}, []
    complete = {}
    for phase, capability in (("prefill", "prefill"), ("decode", "decode_full")):
        if phase == "decode" and cluster.af.enabled:
            continue
        groups = {}
        for index, worker in enumerate(workers):
            if capability in worker.capabilities:
                groups.setdefault(worker.execution_domain or phase, []).append(index)
        names = []
        for name, group in groups.items():
            indices = tuple(group)
            if indices not in complete:
                complete[indices] = _complete_pool(cluster, workers, name, indices)
            pool = complete[indices]
            pools[pool.name] = pool
            names.append(pool.name)
        if names:
            rules.append(Rule(names[0], phase, alternatives=tuple(names[1:])))
    if cluster.af.enabled:
        devices = {w.physical_worker_ref.identity: i for i, w in enumerate(workers)}
        attention, ffn = cluster.af_domains
        for domain in (attention, ffn):
            if domain.name in pools:
                raise ConfigurationError(f"duplicate pool {domain.name!r}")
            pools[domain.name] = _domain_pool(domain, devices)
        rules.append(Rule(attention.name, "decode"))
        rules.append(Rule(ffn.name, "decode", "ffn"))
    return Deployment(hardware, pools, tuple(rules), cluster)


def protocol_rules(cluster, model, rules):
    """Apply model-dependent defaults of the legacy expert protocol."""
    if not (cluster.af.enabled and model.is_moe):
        return rules
    attention, _ = cluster.af_domains
    if cluster.af.execution_protocol == "partial_return":
        rules += (Rule(attention.name, "decode", "combine"),)
    if cluster.af.router_location == "a":
        rules += (Rule(attention.name, "decode", "router"),)
    return rules
