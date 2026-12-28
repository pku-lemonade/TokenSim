"""DMA ownership and asynchronous import/export for grouped KV slots."""

from collections import defaultdict
from dataclasses import dataclass, field

from TokenSim.errors import ConfigurationError
from TokenSim.kv_transfer.storage.native import QueuedKVLink
from TokenSim.scheduler.status import Task, WorkerStatus
from TokenSim.workload.request import Request, RequestStatus

from .base import BaseKVConnector
from .transfer import Transfer, check_load, release_load, start_load, submit


@dataclass(eq=False)
class SaveBatch:
    request: Request | None = None
    sources: list = field(default_factory=list)
    candidates: int = 0


class AsyncOffloadConnector(BaseKVConnector):
    supports_grouped_cache = True
    async_offload = True
    per_request_saves = False

    def __init__(self, config, cache_config=None):
        super().__init__(config, cache_config)
        if cache_config is None or cache_config.hybrid_layout is None:
            raise ConfigurationError("Grouped offload requires native grouped KV")
        self.loads = {}
        self.pending_writes = defaultdict(SaveBatch)
        self.write_jobs = 0
        self.profile_baseline = None

    def bind_host(self, worker, utilization):
        self.worker, self.env = worker, worker.env
        self.scheduler = worker.scheduler
        self.manager = self.scheduler.block_manager
        link = worker.hardware_context.link(worker.device.host_link)
        args = dict(utilization=utilization, latency_us=link.latency_us)
        self.read_link = QueuedKVLink(
            self.env, link.bandwidth_per_direction_bytes_per_s, **args
        )
        self.write_link = QueuedKVLink(
            self.env, link.bandwidth_per_direction_bytes_per_s, **args
        )
        self.manager.publish_callbacks.append(self._queue_write)
        self.changed = self.env.event()

    def notify(self):
        if not self.changed.triggered:
            self.changed.succeed()
        self.changed = self.env.event()
        coordinator = getattr(self.worker.engine, "dp_coordinator", None)
        if coordinator is not None and self.worker.id in coordinator.worker_ids:
            coordinator.notify()
        elif (
            self.scheduler.running
            or self.scheduler.waiting
            or self.scheduler.loaded_waiting
        ):
            if self.worker.status == WorkerStatus.WAITING:
                self.worker.status = WorkerStatus.RUNNING
                self.worker.send_task(self.worker, Task.STEP)

    def probe(self, req, local_plan):
        if self.config.kv_role == "kv_producer":
            return local_plan.hit_tokens, ()
        return self.manager.plan_external_reuse(
            req, self.store, local_tokens=local_plan.hit_tokens
        )

    def begin_load(self, req, boundary, hits):
        check_load(self, req)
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
            self.manager.release_request_blocks(req)
            raise
        req.external_cached_context_tokens = boundary - req.gpu_cached_context_tokens
        req.gpu_cached_prefill_tokens = min(
            req.prefill_len, req.gpu_cached_context_tokens
        )
        req.external_cached_prefill_tokens = min(
            req.external_cached_context_tokens,
            max(0, req.prefill_len - req.gpu_cached_prefill_tokens),
        )
        req.cached_prefill_tokens = min(req.prefill_len, boundary)
        req.cached_prefill_blocks = req.cached_prefill_tokens // req.block_size
        req.effective_prefill_tokens = max(0, req.prefill_len - boundary)
        return start_load(self, req, self._load(req, targets, boundary))

    def _load(self, req, targets, boundary):
        issued = self.env.now
        control = getattr(req, "control_prefetch", False)
        ready = False
        transferred = False
        try:
            bytes_ = self._transfer_bytes(page for _, _, page, _ in targets)
            yield self.env.process(self.transfer_load(targets))
            transferred = True
            if (
                not req.cancel_requested
                and self.scheduler.loading.get(req.id) is req
                and req.id in self.manager.tables
            ):
                self.manager.finish_external_import(req, targets, boundary)
                if req.needs_recompute:
                    req.recompute_tokens = max(0, req.context_len - boundary)
                req.start_context_build(boundary)
                req.status = RequestStatus.WAITING
                if control:
                    req.control_prefetch_callback(self.scheduler, req)
                else:
                    self.loaded(req)
                    self.scheduler.loaded_waiting.append(req)
                    ready = True
        finally:
            if not ready:
                release_load(self, req)
            for _, _, page, block in targets:
                self.store.release(page)
                self.manager.unpin_transfer(block)
            self.loads.pop(req.id, None)
            if transferred:
                self._record_transfer(
                    blocks=len(targets),
                    bytes_=bytes_,
                    latency=self.env.now - issued,
                    kind="load",
                )
            self.notify()

    def loaded(self, req):
        """Observe a completed demand import before the request resumes."""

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
        handles = []
        for batch in batches.values():
            if batch.sources or self.per_request_saves:
                self.write_jobs += 1
                handles.append(submit(self, self._save(batch)))
        if not handles:
            return None
        if len(handles) == 1:
            return handles[0]
        return Transfer(self.env.all_of([h.completion for h in handles]))

    def wait_for_save(self):
        self.submit_save()
        return 0.0

    def _save(self, job):
        batch = job.sources
        issued = self.env.now
        published = 0
        try:
            pages = tuple(page for page, _ in batch)
            yield from self._copy("write", pages, job.candidates)
            for page, _ in batch:
                self.store.finish_write(page)
                published += 1
        finally:
            for index, (page, block) in enumerate(batch):
                if index >= published:
                    self.store.abort_write(page)
                self.manager.unpin_transfer(block)
            self.write_jobs -= 1
            if batch and published == len(batch):
                self._record_transfer(
                    blocks=len(batch),
                    bytes_=self._transfer_bytes(pages),
                    latency=self.env.now - issued,
                    kind="save",
                    blocking_latency=0.0,
                )
            self.notify()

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
