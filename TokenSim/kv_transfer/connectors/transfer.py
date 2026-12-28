"""Completion and request detachment for queued KV transfers."""

from dataclasses import dataclass

import simpy

from TokenSim.errors import SimulationStateError
from TokenSim.scheduler.status import Task, WorkerStatus
from TokenSim.workload.request import Request, RequestStatus


class QueuedTransfers:
    """Own queued I/O until completion, even after a reader detaches.

    Each layout pins its own sources and destinations. Only the request
    that still owns those destinations may publish them after the read.
    """

    async_offload = True
    pending_writes = ()

    def bind_transfers(self, worker):
        self.worker, self.env = worker, worker.env
        self.scheduler = worker.scheduler
        self.manager = self.scheduler.block_manager
        self.loads = {}
        self.write_jobs = 0
        self.changed = self.env.event()

    @property
    def active_jobs(self):
        return len(self.loads) + self.write_jobs

    @property
    def pending_io(self):
        return bool(self.active_jobs or self.pending_writes)

    def defer_lookup(self, req, local_plan):
        """A pending metadata dependency can yield admission to another request."""
        return False

    def begin_load(self, req, boundary, hits):
        """Acquire both ends before the worker yields to another request."""
        if req.id in self.loads or req.id in self.scheduler.loading:
            raise SimulationStateError(f"Request {req.id} already has a KV load")
        pins = None
        try:
            pins = self._pin_load(req, hits)
            local = req.gpu_cached_context_tokens
            req.apply_context_reuse(local, boundary - local)
        except Exception:
            if pins is not None:
                self._unpin_load(pins)
            self.manager.release_request_blocks(req)
            self.on_request_released(req)
            raise
        req.status = RequestStatus.WAITING_FOR_KV
        self.scheduler.loading[req.id] = req
        return self._submit(self._load(req, boundary, pins), req)

    def _load(self, req, boundary, pins):
        ready = False
        try:
            yield from self._read(req, pins)
            if (
                not req.cancel_requested
                and self.scheduler.loading.get(req.id) is req
                and self.manager.block_table.get_num_blocks(req.id)
            ):
                self._publish_load(req, boundary, pins)
                if not req.control_prefetch:
                    self.scheduler.loaded_waiting.append(req)
                    ready = True
        finally:
            if not ready:
                self._release_load(req)
            self._unpin_load(pins)

    def _resume(self, req, boundary, *prefetch_args):
        if req.needs_recompute:
            req.recompute_tokens = max(0, req.context_len - boundary)
        req.start_context_build(boundary)
        req.status = RequestStatus.WAITING
        if req.control_prefetch:
            req.control_prefetch_callback(self.scheduler, req, *prefetch_args)

    def _release_load(self, req):
        # Foreground cancellation can already have detached this request and
        # released its allocation. Only the DMA references survive that release.
        if self.scheduler.loading.get(req.id) is req:
            self.scheduler.loading.pop(req.id)
            getattr(self.scheduler, "inflight_prefills", {}).pop(req.id, None)
            self.manager.release_request_blocks(req)
            self.on_request_released(req)
        if req.control_prefetch:
            req.release_logical_blocks()

    def _submit(self, operation, req=None):
        """A load belongs to a reader. Accepted writes outlive the producer."""
        engine = getattr(self.worker, "engine", None)

        def run():
            try:
                yield from operation
            except Exception as error:
                # Record the failure before the last job leaves the drain set.
                if hasattr(engine, "record_worker_failure"):
                    engine.record_worker_failure(self.worker.id, error)
                raise
            finally:
                if req is None:
                    self.write_jobs -= 1
                else:
                    del self.loads[req.id]
                self.notify()

        completion = self.env.process(run())
        if req is None:
            self.write_jobs += 1
        else:
            self.loads[req.id] = completion
        return Transfer(completion, req, engine)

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


@dataclass(frozen=True, slots=True)
class Transfer:
    """The DMA process outlives a cancelled requester and releases its own pins."""

    completion: simpy.Event
    _request: Request | None = None
    _engine: object | None = None

    def cancel(self) -> bool:
        """Detach a reader. Accepted background writes have no remaining owner."""
        req = self._request
        if req is None or req.cancel_requested or self.completion.triggered:
            return False
        if req.control_prefetch:
            req.cancel_requested = True
        else:
            self._engine.cancel_requests([req])
        return True
