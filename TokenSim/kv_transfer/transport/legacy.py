"""Blocking P/D timing for deployments without a shared endpoint fabric."""

from itertools import groupby
from math import ceil

from TokenSim.errors import ConfigurationError
from TokenSim.kv_transfer.connectors.base import flatten_connectors
from TokenSim.kv_transfer.connectors.metadata import KVConnectorMetadata
from TokenSim.kv_transfer.connectors.mooncake import MooncakeConnector
from TokenSim.kv_transfer.connectors.noop import NoopConnector
from TokenSim.kv_transfer.connectors.p2p import P2PConnector
from TokenSim.deployment.kv import payload_bytes

from .lifecycle import select_decode_target
from .pages import UniformHandoff


def validate_legacy_handoff(engine):
    """Require explicit endpoint transport for native grouped KV copies."""
    for source in engine.prefill_workers.workers:
        if source.role != "prefill":
            continue
        for target in engine.decode_workers.workers:
            managers = (
                getattr(worker.scheduler, "block_manager", None)
                for worker in (source, target)
            )
            if any(getattr(manager, "grouped_cache", False) for manager in managers):
                raise ConfigurationError("Grouped P/D requires pd_endpoint_limits")


def _requires_shard_reshaping(source, target):
    return any(
        worker.parallel_config.tensor_parallel_size != 1
        or worker.parallel_config.pipeline_parallel_size != 1
        for worker in (source, target)
    ) and any(worker.execution_domain is not None for worker in (source, target))


def _direct_sender(connector):
    for leaf in flatten_connectors(connector):
        if isinstance(leaf, (MooncakeConnector, P2PConnector)):
            return leaf
    return None


def _account(worker, connector, plan, kind):
    """Keep the active scheduler step's connector metadata intact."""
    if connector is None:
        # A storage connector only knows prefix objects, not direct P/D loads.
        worker.connector.stats.record_transfer(
            blocks=plan.blocks, bytes_=plan.bytes, latency=plan.latency, kind=kind
        )
        return plan.latency
    previous = connector._metadata
    metadata = KVConnectorMetadata(connector_name=connector.name)
    try:
        if kind == "save":
            metadata.saves.append(plan)
            connector.bind_connector_metadata(metadata)
            return connector.wait_for_save()
        metadata.loads.append(plan)
        connector.bind_connector_metadata(metadata)
        return connector.start_load_kv()
    finally:
        connector.bind_connector_metadata(previous)


def _plan(sender, target, jobs):
    source = _direct_sender(sender.connector)
    transport = source or P2PConnector(sender.kv_transfer_config, sender.cache_config)
    receiver = next(
        (
            leaf
            for leaf in flatten_connectors(target.connector)
            if isinstance(leaf, (type(transport), NoopConnector))
        ),
        None,
    )
    size = sum(payload_bytes(sender.cache_config, job["missing"]) for job in jobs)
    if not size:
        return None, 0
    latency = (
        sender.estimate_transfer_latency(target.id, payload_bytes=size)
        if isinstance(transport, P2PConnector)
        else None
    )
    indices = {job["request"].id: job["indices"] for job in jobs}
    layout = (
        dict(request_block_indices=indices)
        if isinstance(transport, MooncakeConnector)
        else dict(
            request_block_counts={key: len(value) for key, value in indices.items()}
        )
    )
    plan = transport.build_transfer_plan(
        requests=[job["request"] for job in jobs],
        source_worker_id=sender.id,
        target_worker_id=target.id,
        kind="load",
        latency=latency,
        payload_bytes=size,
        **layout,
    )
    _account(sender, source, plan, "save")
    return plan, _account(target, receiver, plan, "load")


class BlockingHandoff(UniformHandoff):
    """Run each connector batch at its decode worker's next step boundary."""

    def __init__(self, engine):
        validate_legacy_handoff(engine)
        super().__init__(engine, None)
        for worker in engine.decode_workers.workers:
            worker.pending_handoffs = []

    def _record(self, job, kind, **fields):
        # The connector trace records one interval for the entire batch.
        pass

    def report(self):
        # Blocking transfers are exported with connector statistics.
        return None

    def dispatch(self, sender, requests):
        width = ceil(len(requests) / len(self.engine.decode_workers))
        for i in range(0, len(requests), width):
            batch = requests[i : i + width]
            target = select_decode_target(self.engine, batch)
            if _requires_shard_reshaping(sender, target):
                raise ConfigurationError(
                    "Independent legacy P/D requires TP1/PP1 on both sides"
                )
            group = object()
            for req in batch:
                self._begin(req, sender, target, batch=group)

    def _transfer(self, job):
        from TokenSim.scheduler.engine.messages import Task, WorkerStatus

        if not (yield from self._reserve(job)):
            return
        target = job["target"]
        target.pending_handoffs.append(job)
        target.pending_admissions += 1
        job["queued"] = True
        if target.status == WorkerStatus.WAITING:
            target.status = WorkerStatus.RUNNING
            self.engine.send_task(target, Task.STEP)

    def cancel(self, req):
        job = self.jobs.get(req.id)
        if job and job.get("queued"):
            target = job["target"]
            target.pending_handoffs.remove(job)
            target.pending_admissions -= 1
            self._finish_cancel(job)
            return True
        return super().cancel(req)

    def receive(self, target):
        # Later arrivals wait for the next boundary; no copy overlaps a
        # running decode step at this worker.
        jobs, target.pending_handoffs = target.pending_handoffs, []
        target.pending_admissions -= len(jobs)
        for job in jobs:
            job["queued"] = False
        try:
            for _, group in groupby(jobs, key=lambda job: job["batch"]):
                batch = []
                for job in group:
                    if job["request"].cancel_requested:
                        self._finish_cancel(job)
                    else:
                        batch.append(job)
                if not batch:
                    continue
                plan, delay = _plan(batch[0]["sender"], target, batch)
                if delay:
                    if self.engine.trace_session is not None:
                        self.engine.trace_session._record_load(target, (plan,), delay)
                    yield self.env.timeout(delay)
                for job in batch:
                    self._complete(job, 0)
        except Exception:
            for job in jobs:
                if job["request"].id in self.jobs:
                    self._finish(job, "transfer_failed")
            raise

    def _enqueue_decode(self, job):
        req = job["request"]
        job["target"].scheduler.add_requests([req])
        if not job["reserved"]:
            self.admitted(req)
