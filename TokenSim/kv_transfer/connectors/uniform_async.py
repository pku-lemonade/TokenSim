"""Queued uniform storage with native keys, GPU ownership and pluggable media."""

from dataclasses import asdict, replace

from TokenSim.errors import ConfigurationError, SimulationStateError
from TokenSim.kv_transfer.io_observation import IOObservation
from TokenSim.kv_transfer.storage.online_config import OnlineStoragePolicy
from TokenSim.kv_transfer.storage.uniform_state import (
    UniformStoreState,
    UniformStoreView,
)

from .block_store.client import UniformStoreClient
from .transfer import QueuedTransfers, submit


class UniformAsyncStore(QueuedTransfers, UniformStoreClient):
    name = "UniformAsyncStore"
    supports_grouped_cache = False

    def __init__(self, config, cache_config=None):
        extra = dict(config.kv_connector_extra_config)
        self.policy = OnlineStoragePolicy.from_mapping(extra.pop("online_policy", {}))
        extra.setdefault("load_async", True)
        extra.setdefault("transfer_overlap", True)
        if not extra["load_async"] or not extra["transfer_overlap"]:
            raise ConfigurationError(
                "UniformAsyncStore requires asynchronous transfer overlap"
            )
        if cache_config is None or cache_config.hybrid_layout is not None:
            raise ConfigurationError(
                "UniformAsyncStore requires a uniform cache geometry"
            )
        if cache_config.parallel_config.pipeline_parallel_size != 1:
            raise ConfigurationError("UniformAsyncStore currently requires PP1")
        super().__init__(replace(config, kv_connector_extra_config=extra), cache_config)
        if self.block_bytes > self.policy.save_batch_bytes:
            raise ConfigurationError(
                "A physical KV object must fit the configured save batch"
            )
        if not self.policy.backend_includes_transport and (
            self.options.fixed_latency_us is None
            or self.options.bandwidth_bytes_per_s is None
        ):
            raise ConfigurationError(
                "Explicit transport requires a fixed latency and bandwidth"
            )
        self._saved_request_ids = set()
        self.policy_stats = dict(reuse_rejected_bytes=0)

    def bind_runtime(self, worker):
        super().bind_runtime(worker)
        if worker.mtp_num_speculative_tokens:
            raise ConfigurationError("Uniform queued storage requires ordinary decode")
        self.bind_transfers(worker)
        self.manager.transfer_references = {}
        if not hasattr(self.service, "uniform_queue_state"):
            self.service.uniform_queue_state = UniformStoreState(
                self.env, self.service, self.policy
            )
        self.state = self.service.uniform_queue_state
        if self.state.policy != self.policy:
            raise ConfigurationError(
                "Shared queued clients require matching online policies"
            )
        self.store = UniformStoreView(self.state)
        self.observation = IOObservation(worker)

    def pin_gpu(self, blocks):
        for i, block in enumerate(blocks):
            try:
                self.manager.gpu_allocator.acquire(block)
            except Exception:
                self.unpin_gpu(reversed(blocks[:i]))
                raise
            key = block.block_number
            self.manager.transfer_references[key] = (
                self.manager.transfer_references.get(key, 0) + 1
            )

    def unpin_gpu(self, blocks):
        for block in blocks:
            key = block.block_number
            count = self.manager.transfer_references.get(key, 0)
            if not count:
                raise SimulationStateError("Invalid uniform DMA reference release")
            self.manager.gpu_allocator.free(block)
            remaining = count - 1
            if remaining:
                self.manager.transfer_references[key] = remaining
            else:
                self.manager.transfer_references.pop(key)

    def wire_latency(self, size, *, read_keys=None):
        if self.policy.backend_includes_transport:
            store = self.service.store
            if store.offload is not None:
                # Only offloaded objects have a backend estimate.
                if read_keys is None:
                    return 0.0
                size = self.block_bytes * sum(
                    store.object_tier(k) == "memory" for k in read_keys
                )
            return self.transport_seconds(size)
        return (
            self.options.fixed_latency_us / 1e6
            + size / self.options.bandwidth_bytes_per_s
        )

    def probe(self, req, local_plan):
        if self.config.kv_role == "kv_producer" or not self.options.enable_lookup:
            return local_plan.hit_tokens, ()
        local = local_plan.hit_tokens
        keys = self._match(req, local, self.env.now)
        boundary = min(local + len(keys) * self.block_size, max(0, req.context_len - 1))
        return boundary, keys

    def _pin_load(self, req, keys):
        offset = req.gpu_cached_context_tokens // self.block_size
        blocks = self.manager.block_table.get_blocks(req.id)[
            offset : offset + len(keys)
        ]
        if not keys or len(blocks) != len(keys):
            raise ValueError(
                "Uniform load destination does not cover its source prefix"
            )
        self.state.pin(keys)
        try:
            self.pin_gpu(blocks)
        except Exception:
            self.state.unpin(keys)
            raise
        return tuple(keys), blocks, offset

    def _read(self, req, pins):
        keys, _, _ = pins
        issued = self.env.now
        size = len(keys) * self.block_bytes
        wire = self.wire_latency(size, read_keys=keys)

        def read():
            return wire + self.service.store.get(
                list(keys),
                None,
                now=self.env.now,
                initial_delay=wire,
                stats=self.mooncake_stats,
            )

        yield self.env.process(
            self.state.transaction(
                "read",
                size,
                read,
                prefetch=req.control_prefetch,
                tags=dict(request_id=req.id, worker_id=self.worker.id),
            )
        )
        self.record_transfer(
            "load",
            len(keys),
            size,
            self.env.now - issued,
            blocking=not req.control_prefetch,
        )
        self.observation.read(req, issued, self.env.now, prefetch=req.control_prefetch)

    def _publish_load(self, req, boundary, pins):
        keys, blocks, offset = pins
        target_keys = req.input_cache_keys[offset : offset + len(keys)]
        self.manager.kv_cache_manager.register_blocks(blocks, target_keys)
        self._resume(req, boundary, blocks)
        if not req.control_prefetch:
            self._record_restore(keys, req.external_cached_context_tokens)

    def _unpin_load(self, pins):
        keys, blocks, _ = pins
        self.state.unpin(keys)
        self.unpin_gpu(blocks)

    def on_new_request(self, req):
        keys = self._keys_for_request(req)
        self.state.observe(keys)

    def on_tokens_computed(self, req):
        if self.config.kv_role == "kv_consumer" or req.cancel_requested:
            return
        if req.num_computed_tokens < req.prefill_len:
            return
        if (
            self.options.save_policy != "every_step"
            and req.id in self._saved_request_ids
        ):
            return
        self._saved_request_ids.add(req.id)
        keys = self._keys_for_request(req)
        blocks = self.manager.block_table.get_blocks(req.id)[: len(keys)]
        self.queue_save(keys, blocks, request_id=req.id)

    def queue_save(self, keys, blocks, *, declared_wait=False, request_id=None):
        if (
            self.config.kv_role == "kv_consumer"
            or self.options.admission_policy == "never"
        ):
            return ()
        if len(keys) != len(blocks):
            raise ValueError("Uniform save needs one source block per object")
        selected = []
        missing = set(self.service.store.missing_indices(list(keys)))
        for index, (key, block) in enumerate(zip(keys, blocks)):
            name = key.to_string()
            if self._aligned and (
                index not in missing or name in self.state.pending_keys
            ):
                continue
            if (
                not declared_wait
                and self.state.count(key) < self.policy.reuse_threshold
            ):
                self.policy_stats["reuse_rejected_bytes"] += self.block_bytes
                continue
            selected.append((key, block))
        batch = max(1, self.policy.save_batch_bytes // self.block_bytes)
        transfers = []
        for offset in range(0, len(selected), batch):
            items = selected[offset : offset + batch]
            size = len(items) * self.block_bytes
            if not self.state.queue.reserve_write(size):
                continue
            keys = tuple(k for k, _ in items)
            blocks = tuple(b for _, b in items)
            try:
                self.pin_gpu(blocks)
            except Exception:
                self.state.queue.release_write(size)
                raise
            self.state.pending_keys.update(k.to_string() for k in keys)
            self.write_jobs += 1
            transfers.append(submit(self, self._save(keys, blocks, request_id)))
        return tuple(transfers)

    def _save(self, keys, blocks, request_id):
        issued = self.env.now
        size = len(keys) * self.block_bytes
        try:

            def write():
                wire = self.wire_latency(size)
                timing = self.service.store.put_with_timing(
                    list(keys),
                    now=self.env.now,
                    initial_delay=wire,
                    stats=self.mooncake_stats,
                )
                return wire + timing.accounting_latency

            yield self.env.process(
                self.state.transaction(
                    "write",
                    size,
                    write,
                    write_keys=keys,
                    tags=dict(request_id=request_id, worker_id=self.worker.id),
                )
            )
            self.record_transfer(
                "save", len(keys), size, self.env.now - issued, blocking=False
            )
        finally:
            for key in keys:
                name = key.to_string()
                self.state.pending_keys[name] -= 1
                if not self.state.pending_keys[name]:
                    del self.state.pending_keys[name]
            self.unpin_gpu(blocks)
            self.write_jobs -= 1
            self.notify()

    def wait_for_save(self):
        return 0.0

    def record_transfer(self, kind, blocks, size, seconds, *, blocking):
        wait = seconds if blocking else 0.0
        self.stats.record_transfer(
            blocks=blocks,
            bytes_=size,
            latency=seconds,
            kind=kind,
            blocking_latency=wait,
        )
        self.mooncake_stats.record_transfer(
            bytes_=size, latency=seconds, kind=f"store_{kind}", blocking_latency=wait
        )

    def on_request_released(self, req):
        super().on_request_released(req)
        self._saved_request_ids.discard(req.id)

    def request_finished(self, req, block_ids):
        self.on_request_released(req)
        return False, None

    def describe(self):
        return dict(
            backend=self.name,
            storage=self.store.describe(),
            online_policy=asdict(self.policy),
            active_loads=len(self.loads),
            active_writes=self.write_jobs,
            policy_stats=self.policy_stats,
        )
