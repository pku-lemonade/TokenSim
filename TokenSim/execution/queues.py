"""Physical queues shared by placed kernels, complete forwards and KV copies."""

from itertools import chain, count

from TokenSim.comm.resources import DomainScheduler
from TokenSim.latency.operations import PlacementCosts


def bind_operations(executor, engine):
    """Allocate the shared physical queues once per run."""
    executor.costs = PlacementCosts(engine)
    executor.links = engine.hardware.links
    executor.queue = DomainScheduler(
        engine.env,
        chain(
            (f"worker:{worker.id}" for worker in engine.workers),
            (
                f"{level.link}:{lane}:{worker.id}"
                for level in engine.placement.topology.levels
                for worker in engine.workers
                for lane in ("send", "receive", "link")
            ),
        ),
    )
    executor.submissions = count()
    executor.replicas = {}
    executor.captures = {}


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
