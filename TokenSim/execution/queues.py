"""Physical queues shared by placed kernels, complete forwards and KV copies."""

from itertools import chain, count

import simpy

from TokenSim.comm.domain_scheduler import DomainScheduler
from TokenSim.latency.operations import PlacementCosts


def bind_operations(executor, engine):
    """Allocate the shared physical queues once per run."""
    executor.costs = PlacementCosts(engine)
    executor.links = engine.hardware.links
    executor.queue = DomainScheduler(
        engine.env,
        chain(
            (f"worker:{worker}" for worker in engine.plan.worker_ids.values()),
            (
                f"{level.link}:{lane}:{worker}"
                for level in engine.placement.topology.levels
                for worker in engine.plan.worker_ids.values()
                for lane in ("send", "receive", "link")
            ),
        ),
    )
    executor.submissions = count()
    executor.replicas = {}
    executor.captures = {}
    pools = engine.plan.deployment.pools
    owners = max(pools[p.owner].dp for p in (engine.plan.prefill, engine.plan.decode))
    executor.max_rows = owners * (
        engine.config.max_num_batched_tokens
        or engine.config.max_num_seqs * engine.model_spec.max_position_embeddings
    )
    executor.policies = engine.plan.batching
    executor.credits = {
        name: simpy.Resource(engine.env, capacity=policy.max_inflight)
        for name, policy in executor.policies.items()
        if policy.max_inflight
    }


def network_resources(executor, layout, senders, receivers, *, collective=False):
    """Reserve each participating link level, with independent full-duplex lanes."""
    topology = executor.plan.topology.topology
    levels = (
        (i for i, fan in enumerate(layout.fan) if fan > 1)
        if collective
        else (layout.lowest_common_level,)
    )
    keys = []
    for index in levels:
        link = topology.level_link(index, executor.links)
        if link.duplex == "full":
            keys.extend(f"{link.link_id}:send:{w}" for w in senders)
            keys.extend(f"{link.link_id}:receive:{w}" for w in receivers)
        else:
            keys.extend(f"{link.link_id}:link:{w}" for w in (*senders, *receivers))
    return tuple(dict.fromkeys(keys))


def transfer_cost(executor, source, target, nbytes):
    layout = executor.plan.topology.layout((source, target))
    keys = network_resources(executor, layout, (source,), (target,))
    return keys, executor.costs.links[source].point_to_point(nbytes, layout)
