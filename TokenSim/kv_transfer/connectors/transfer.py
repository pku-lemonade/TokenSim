"""Completion and request detachment for queued KV transfers."""

from dataclasses import dataclass

import simpy

from TokenSim.errors import SimulationStateError
from TokenSim.scheduler.status import Task, WorkerStatus
from TokenSim.workload.request import Request, RequestStatus


class QueuedTransfers:
    """Wake the worker or its DP coordinator and expose one drain condition."""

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
        if getattr(req, "control_prefetch", False):
            req.cancel_requested = True
        else:
            self._engine.cancel_requests([req])
        return True


def submit(connector, operation, req=None):
    engine = getattr(connector.worker, "engine", None)

    def checked():
        try:
            yield from operation
        except Exception as error:
            # The final job can leave the drain set before SimPy processes
            # its failure event. Record the error at release time as well.
            if hasattr(engine, "record_worker_failure"):
                engine.record_worker_failure(connector.worker.id, error)
            raise

    return Transfer(connector.env.process(checked()), req, engine)


def check_load(connector, req):
    if req.id in connector.loads or req.id in connector.scheduler.loading:
        raise SimulationStateError(f"Request {req.id} already has a KV load")


def start_load(connector, req, operation):
    req.status = RequestStatus.WAITING_FOR_KV
    connector.scheduler.loading[req.id] = req
    transfer = submit(connector, operation, req)
    connector.loads[req.id] = transfer.completion
    return transfer


def release_load(connector, req):
    # Foreground cancellation can already have detached this request and
    # released its allocation. Only the DMA references survive that release.
    if connector.scheduler.loading.get(req.id) is req:
        connector.scheduler.loading.pop(req.id)
        getattr(connector.scheduler, "inflight_prefills", {}).pop(req.id, None)
        connector.manager.release_request_blocks(req)
        connector.on_request_released(req)
    if getattr(req, "control_prefetch", False):
        req.release_logical_blocks()
