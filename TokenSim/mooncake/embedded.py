"""Rank-local DRAM allocation and cross-node transfers under one Mooncake master."""

import random
from collections import Counter

from TokenSim.kv_transfer.storage.native import PageSegment
from TokenSim.kv_transfer.transport.fabric import EndpointFabric

from .transfer_engine import TransferEngineSimulator


def node_of(worker):
    placement = getattr(worker, "placement", None)
    node = placement.node_id(worker.id) if placement is not None else 0
    return getattr(worker, "network", "default"), node


class EmbeddedPool:
    """Allocate whole objects on one segment and share each node's NIC lanes."""

    def __init__(self, env, config, seed):
        self.env = env
        self.strategy = config.allocation_strategy
        self.rng = random.Random(f"{seed}:{config.master_server_address}:segments")
        self.segments = []
        self.remote_bytes = dict(read=0, write=0)
        self.fabric = None
        if not config.operation_profile:
            network = TransferEngineSimulator(config).network()
            self.utilization = network["utilization"]
            rate = network["bandwidth_bytes_per_s"] * self.utilization
            self.fabric = EndpointFabric(
                env,
                send_bytes_per_second=rate,
                receive_bytes_per_second=rate,
                launch_seconds=network["latency_us"] / 1e6,
                record_history=False,
            )

    def register(self, worker, capacity):
        node = node_of(worker)
        self.segments.append(PageSegment(node, capacity))
        self.segments.sort(key=lambda s: (s.node, s.capacity_bytes))
        if self.fabric and worker is not None:
            link = worker.hardware_context.link(worker.nettype)
            self.fabric.limit_endpoint(
                node, link.bandwidth_per_direction_bytes_per_s * self.utilization
            )

    def choose(self, size, origin):
        eligible = [s for s in self.segments if s.free_bytes >= size]
        if not eligible:
            return None
        if self.strategy == "local_first":
            eligible = [s for s in eligible if s.node == origin] or eligible
        return self.rng.choice(eligible)

    def transfer(self, origin, kind, pages):
        sizes = Counter()
        for view in pages:
            node = view.page.segment.node
            if node != origin:
                sizes[node] += view.bytes
        jobs = []
        for node, size in sizes.items():
            source, target = (node, origin) if kind == "read" else (origin, node)
            jobs.append(self.env.process(self.fabric.transfer(source, target, size)))
        if jobs:
            yield self.env.all_of(jobs)
            self.remote_bytes[kind] += sum(sizes.values())

    def describe(self):
        return dict(
            allocation_strategy=self.strategy,
            segments=len(self.segments),
            nodes=len({s.node for s in self.segments}),
            network_bytes=dict(self.remote_bytes) if self.fabric else None,
        )
