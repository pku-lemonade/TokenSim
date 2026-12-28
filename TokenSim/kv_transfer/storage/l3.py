"""Shared KV service with client-independent capacity and transaction timing."""

from TokenSim.errors import ConfigurationError
from TokenSim.storage.interfaces import service_seconds

from .native import QueuedKVLink
from .queue import QueueLimits, StorageQueue


def shared_l3(env, identity, signature, create, *, on_reuse=None):
    """Share one pool per simulation and reject conflicting resource descriptions."""
    if env is None:
        return create()
    if not hasattr(env, "l3_services"):
        env.l3_services = {}
    pools = env.l3_services
    if identity not in pools:
        service = create()
        pools[identity] = (signature, service)
        return service
    expected, service = pools[identity]
    if signature != expected:
        raise ConfigurationError(
            f"L3 clients of {identity} need compatible store settings and payload formats"
        )
    if on_reuse is not None:
        on_reuse(service)
    return service


class L3Service:
    """Schedule a copy through its host, network and optional media queues."""

    def __init__(self, env, store, *, network=None, medium=None, read_priority=False):
        self.env = env
        self.store = store
        self.medium = medium
        self.queue = (
            StorageQueue(env, QueueLimits(read_priority=read_priority))
            if medium
            else None
        )
        self.links = (
            {kind: QueuedKVLink(env, **network) for kind in ("read", "write")}
            if network
            else {}
        )
        self.namespaces = {}
        self.completed = {"read": 0, "write": 0}
        self.pending = {"read": 0, "write": 0}
        self.clients = []

    def namespace(self, worker, scope=()):
        """All compatible data-parallel replicas share one logical key space."""
        layout = worker.scheduler.block_manager.layout
        descriptor = (
            scope,
            worker.model_spec.cache_signature(),
            worker.parallel_config.tensor_parallel_size,
            worker.parallel_config.pipeline_parallel_size,
            worker.tp_rank,
            worker.pp_rank,
            tuple(layout.groups),
            layout.physical_slot_bytes,
        )
        return self.namespaces.setdefault(descriptor, object())

    def attach(self, client, settings=None):
        self.clients.append(client)
        return dict(
            remote=self.store, namespace=self.namespace(client.worker, settings)
        )

    def transfer(self, client, kind, pages, *, host=None):
        pages = tuple(pages)
        size = sum(page.bytes for page in pages)
        if not size:
            return
        self.pending[kind] += size
        try:
            yield from self._serve(client, kind, pages, size, host)
            self.completed[kind] += size
        finally:
            self.pending[kind] -= size

    def _serve(self, client, kind, pages, size, host):
        if kind == "write" and host is not None:
            yield self.env.process(host.transfer(size))
        if kind == "read" and self.medium:
            yield from self._media(kind, size)
        yield from self._network(client, kind, pages, size)
        if kind == "write" and self.medium:
            yield from self._media(kind, size)
        if kind == "read" and host is not None:
            yield self.env.process(host.transfer(size))

    def _network(self, client, kind, pages, size):
        if kind in self.links:
            worker = client.worker
            limit = worker.hardware_context.link(
                worker.nettype
            ).bandwidth_per_direction_bytes_per_s
            yield self.env.process(
                self.links[kind].transfer(size, bandwidth_limit=limit)
            )

    def _media(self, kind, size):
        if kind == "write":
            self.queue.reserve_write(size)
        yield from self.queue.execute(
            kind, size, lambda: service_seconds(self.medium, kind, size)
        )

    def describe(self):
        return dict(
            storage=self.store.describe(),
            **{f"network_{kind}": link.describe() for kind, link in self.links.items()},
            backend_queue=self.queue.describe() if self.queue else None,
            completed_bytes=dict(self.completed),
            pending_bytes=dict(self.pending),
            media=self.medium.describe() if self.medium else None,
        )

    def coverage(self):
        """Count distinct ready content objects; this does not imply full-prefix validity."""
        l1, l2 = {}, {}
        replicated_l2 = 0
        for client in self.clients:
            sizes = {g.group_id: g.group_bytes for g in client.manager.layout.groups}
            for block in getattr(client.manager, "blocks", ()):
                key = block.block_hash
                if key is not None:
                    l1[client.store.remote_key(key)] = sizes[key[0]]
            local = getattr(client.store, "local", None)
            if local is None:
                continue
            for key, page in local.pages.items():
                if page.ready:
                    size = page.payload_bytes
                    l2[client.store.remote_key(key)] = size
                    replicated_l2 += size
        l3 = {
            key: page.payload_bytes
            for key, page in self.store.pages.items()
            if page.ready
        }
        union = dict(l1)
        union.update(l2)
        union.update(l3)
        return dict(
            l1_unique_payload_bytes=sum(l1.values()),
            l2_unique_payload_bytes=sum(l2.values()),
            l2_replicated_payload_bytes=replicated_l2,
            l3_unique_payload_bytes=sum(l3.values()),
            l2_l3_overlap_payload_bytes=sum(l2[k] for k in l2.keys() & l3.keys()),
            all_tier_unique_payload_bytes=sum(union.values()),
            all_tier_unique_objects=len(union),
            scope="complete content objects across physical shard namespaces; not reusable context coverage",
        )
