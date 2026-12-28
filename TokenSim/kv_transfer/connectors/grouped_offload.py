"""DMA ownership and asynchronous import/export for grouped KV slots."""

from collections import defaultdict
from dataclasses import dataclass, field

from TokenSim.errors import ConfigurationError
from TokenSim.kv_transfer.storage.native import QueuedKVLink
from TokenSim.workload.request import Request

from .base import BaseKVConnector
from .transfer import QueuedTransfers, Transfer


@dataclass(eq=False)
class SaveBatch:
    request: Request | None = None
    sources: list = field(default_factory=list)
    candidates: int = 0
    released: int = 0
    published: int = 0

    def publish(self, store, chunk):
        for page, _ in chunk:
            store.finish_write(page)
            self.published += 1


class AsyncOffloadConnector(QueuedTransfers, BaseKVConnector):
    supports_grouped_cache = True
    per_request_saves = False
    require_prefix = False

    def __init__(self, config, cache_config=None):
        super().__init__(config, cache_config)
        if cache_config is None or cache_config.hybrid_layout is None:
            raise ConfigurationError("Grouped offload requires native grouped KV")
        self.lookup_enabled = config.kv_role != "kv_producer"
        self.pending_writes = defaultdict(SaveBatch)
        self.profile_baseline = None

    def bind_host(self, worker, utilization):
        self.bind_transfers(worker)
        link = worker.hardware_context.link(worker.device.host_link)
        args = dict(utilization=utilization, latency_us=link.latency_us)
        self.read_link = QueuedKVLink(
            self.env, link.bandwidth_per_direction_bytes_per_s, **args
        )
        self.write_link = QueuedKVLink(
            self.env, link.bandwidth_per_direction_bytes_per_s, **args
        )
        self.manager.publish_callbacks.append(self._queue_write)

    def probe(self, req, local_plan):
        if not self.lookup_enabled:
            return local_plan.hit_tokens, ()
        return self.manager.plan_external_reuse(
            req,
            self.store,
            local_tokens=local_plan.hit_tokens,
            require_prefix=self.require_prefix,
        )

    def _pin_load(self, req, hits):
        acquired = []
        targets = ()
        pinned = 0
        try:
            for _, pairs in hits:
                for _, page in pairs:
                    self.store.acquire(page)
                    acquired.append(page)
            targets = self.manager.allocate_external_destinations(req, hits)
            for _, _, _, block in targets:
                self.manager.pin_transfer(block)
                pinned += 1
        except Exception:
            for _, _, _, block in reversed(targets[:pinned]):
                self.manager.unpin_transfer(block)
            for page in reversed(acquired):
                self.store.release(page)
            raise
        return targets

    def _read(self, req, targets):
        issued = self.env.now
        yield self.env.process(self.transfer_load(targets))
        self._record_transfer(
            blocks=len(targets),
            bytes_=self._transfer_bytes(page for _, _, page, _ in targets),
            latency=self.env.now - issued,
            kind="load",
        )

    def _publish_load(self, req, boundary, targets):
        self.manager.finish_external_import(req, targets, boundary)
        self._resume(req, boundary)
        if not req.control_prefetch:
            self.loaded(req)

    def _unpin_load(self, targets):
        for _, _, page, block in targets:
            self.store.release(page)
            self.manager.unpin_transfer(block)

    def loaded(self, req):
        """Observe a completed demand import."""

    def transfer_load(self, targets):
        yield from self._copy("read", tuple(row[2] for row in targets))

    def _copy(self, kind, pages, candidates=0):
        link = self.read_link if kind == "read" else self.write_link
        yield self.env.process(link.transfer(self._transfer_bytes(pages)))

    def _queue_write(self, group, index, block, req):
        if self.config.kv_role == "kv_consumer":
            return
        controller = getattr(self.scheduler, "cache_controller", None)
        if controller is not None and controller.skip_write(self.manager, block, req):
            return
        key = req.id if self.per_request_saves else None
        batch = self.pending_writes[key]
        if self.per_request_saves and batch.request is None:
            batch.request = req
        batch.candidates += 1
        page = self.reserve_page(group, block, req)
        if page is None:
            return
        try:
            self.manager.pin_transfer(block)
        except Exception:
            self.store.abort_write(page)
            raise
        batch.sources.append((page, block))

    def reserve_page(self, group, block, req):
        return self.store.reserve_write(block.block_hash, group.group_bytes)

    def submit_save(self):
        batches, self.pending_writes = self.pending_writes, defaultdict(SaveBatch)
        handles = [
            self._submit(self._save(batch))
            for batch in batches.values()
            if batch.sources or self.per_request_saves
        ]
        if not handles:
            return None
        if len(handles) == 1:
            return handles[0]
        return Transfer(self.env.all_of([h.completion for h in handles]))

    def wait_for_save(self):
        self.submit_save()
        return 0.0

    def _save(self, job):
        issued = self.env.now
        try:
            yield from self._write(job)
        finally:
            # A staged chunk may have released its GPU pages before publication.
            for index, (page, block) in enumerate(job.sources):
                if index >= job.published:
                    self.store.abort_write(page)
                if index >= job.released:
                    self.manager.unpin_transfer(block)
        if job.sources:
            self._record_transfer(
                blocks=len(job.sources),
                bytes_=self._transfer_bytes(page for page, _ in job.sources),
                latency=self.env.now - issued,
                kind="save",
                blocking_latency=0.0,
            )

    def _write(self, job):
        pages = tuple(page for page, _ in job.sources)
        yield from self._copy("write", pages, job.candidates)
        job.publish(self.store, job.sources)

    def _transfer_bytes(self, pages):
        return sum(self.manager.layout.physical_slot_bytes for _ in pages)

    def _record_transfer(self, **values):
        self.stats.record_transfer(**values)

    def request_finished(self, req, block_ids):
        self.scheduler.loading.pop(req.id, None)
        return False, None

    def capture_profile_baseline(self):
        self.profile_baseline = dict(
            at=self.env.now,
            read=self.read_link.describe(),
            write=self.write_link.describe(),
        )

    def describe(self):
        return {
            "backend": self.name,
            "profile_baseline": self.profile_baseline,
            "runtime_budget_per_rank_bytes": self.budget_bytes,
            "storage": self.store.describe(),
            "read": self.read_link.describe(),
            "write": self.write_link.describe(),
            "loading_requests": len(self.loads),
            "write_jobs": self.write_jobs,
        }
