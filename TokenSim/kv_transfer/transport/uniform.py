"""Pinned P/D handoff with receiver reservations and shared endpoint transfers."""

import math

from TokenSim.errors import ConfigurationError
from .lifecycle import EndpointHandoff
from TokenSim.deployment.tensors import Copy, kv_transfers


class PDHandoff(EndpointHandoff):
    def __init__(self, engine, specification):
        if (
            engine.parallel_config.tensor_parallel_size != 1
            or engine.parallel_config.pipeline_parallel_size != 1
        ):
            raise ConfigurationError(
                "Endpoint P/D transport requires TP1 independent ordinary workers"
            )
        if engine.config.batching != "paged-attn":
            raise ConfigurationError("Endpoint P/D transport requires paged-attn")
        workers = engine.request_workers
        if not _mapped(engine) and any(
            not w.rank_bindings
            and (
                w.parallel_config.tensor_parallel_size != 1
                or w.parallel_config.pipeline_parallel_size != 1
            )
            for w in workers
        ):
            raise ConfigurationError(
                "Endpoint P/D transport requires TP1/PP1 ordinary workers"
            )
        if any(w.role not in {"prefill", "decode"} for w in workers):
            raise ConfigurationError(
                "Endpoint P/D transport requires dedicated prefill/decode roles"
            )
        if any(
            w.scheduler.block_manager.grouped_cache or w.connector.async_offload
            for w in workers
        ):
            raise ConfigurationError("Endpoint P/D transport requires uniform GPU KV")
        super().__init__(engine, specification)
        for worker in workers:
            worker.scheduler.block_manager.pd_handoff = self

    def notify(self):
        from TokenSim.scheduler.engine.messages import Task, WorkerStatus

        self._signal_change()
        for worker_id in list(self.blocked_workers):
            worker = self.engine.workers[worker_id]
            self.blocked_workers.discard(worker_id)
            if worker.status == WorkerStatus.WAITING and worker.scheduler.waiting:
                worker.status = WorkerStatus.RUNNING
                self.engine.send_task(worker, Task.STEP)

    def dispatch(self, sender, requests):
        manager = sender.scheduler.block_manager
        for req in requests:
            target = self._select_decode_target(req)
            destination = target.scheduler.block_manager
            count = math.ceil(req.context_len / target.block_size)
            if count + destination.watermark_blocks > destination.num_total_gpu_blocks:
                raise ConfigurationError(
                    "P/D handoff cannot fit one request at its receiver"
                )
            pinned = []
            try:
                for block in manager.block_table.get_blocks(req.id):
                    manager.gpu_allocator.acquire(block)
                    pinned.append(block)
                manager.commit_finished_cache(req)
                manager.release_request_blocks(req)
                sender.connector.on_request_released(req)
                self._start(req, sender, target, blocks=pinned, reserved=0, count=count)
            except Exception:
                for block in pinned:
                    manager.gpu_allocator.free(block)
                raise

    def _payloads(self, job):
        target = job["target"]
        source = job["sender"]
        tokens = job["missing_tokens"]
        if not tokens:
            return ()
        if _mapped(self.engine):
            return kv_transfers(
                self.engine.plan,
                self.engine.model_spec,
                source.dp_rank,
                target.dp_rank,
                tokens,
            )
        manager = target.scheduler.block_manager
        if not hasattr(manager, "rank_keys"):
            size = math.ceil(tokens * target.cache_config.size_per_token)
            return [Copy(source.id, target.id, size)]
        workers = {
            w.physical_worker_ref.identity: w.id
            for w in self.engine.workers
            if w.physical_worker_ref is not None
        }
        payloads = []
        for key in manager.rank_keys:
            binding = self.engine.rank_layout.binding(*key)
            size = tokens * binding.kv_partition.bytes_per_token
            payloads.append(
                Copy(source.id, workers[binding.physical_identity], int(size))
            )
        return payloads

    def _transfer(self, job):
        req = job["request"]
        destination = job["target"].scheduler.block_manager
        self._record(job, "receiver_wait")
        while not req.cancel_requested and not destination.can_allocate(req):
            yield self.changed
        if req.cancel_requested:
            self._finish_cancel(job)
            return

        # The allocation pins the resident prefix before taking free pages.
        # It also owns the sampled token's slot, which has no KV to transmit yet.
        reused = destination.allocate(req)
        job["reserved"] = job["count"]
        job["missing_tokens"] = req.num_computed_tokens - reused
        if reused:
            sender = job["sender"].scheduler.block_manager
            prefix = reused // sender.block_size
            for block in job["blocks"][:prefix]:
                sender.gpu_allocator.free(block)
            del job["blocks"][:prefix]
            if self.blocked_workers:
                self.notify()
        payloads = self._payloads(job)
        bytes_ = sum(item.nbytes for item in payloads)
        self._record(
            job,
            "transfer_start",
            bytes=bytes_,
            receiver_reserved_blocks=job["count"],
            receiver_reused_pages=reused // destination.block_size,
            transferred_tokens=job["missing_tokens"],
        )
        if payloads:
            yield from self._copy(payloads)
        self._unpin(job)
        if req.cancel_requested:
            self._finish_cancel(job)
            return
        destination.commit_input_cache(req)
        self._deliver(job, bytes_)

    def _enqueue_decode(self, job):
        from TokenSim.scheduler.engine.messages import Task

        self.engine.send_task(job["target"], Task.ADD, [job["request"]])

    def _unpin(self, job):
        source = job["sender"].scheduler.block_manager
        for block in job["blocks"]:
            source.gpu_allocator.free(block)
        job["blocks"] = []

    def _release_destination(self, job):
        req = job["request"]
        scheduler = job["target"].scheduler
        destination = scheduler.block_manager
        reserved = job["reserved"]
        if reserved:
            destination.release_request_blocks(req)
        else:
            destination.forget_request(req.id)
        scheduler.loaded_waiting = [
            r for r in scheduler.loaded_waiting if r.id != req.id
        ]
        return {"receiver_reserved_blocks": reserved}

    def report(self):
        return dict(
            network=self.fabric.report(),
            lifecycle=self.events,
            pending_requests=len(self.jobs),
            pinned_source_pages=sum(len(j["blocks"]) for j in self.jobs.values()),
            receiver_reserved_pages=sum(j["reserved"] for j in self.jobs.values()),
        )


def _mapped(engine):
    plan = getattr(engine, "plan", None)
    return plan is not None and plan.deployment.cluster is None and plan.disaggregated


def build_pd_handoff(engine, kv_config):
    specification = kv_config.kv_connector_extra_config.get("pd_endpoint_limits")
    if specification is not None and kv_config.kv_connector not in {
        "NoopConnector",
        "P2PConnector",
    }:
        raise ConfigurationError(
            "Endpoint P/D transport requires a GPU-only P2P connector"
        )
    if (
        specification is None
        and _mapped(engine)
        and kv_config.kv_connector in {"NoopConnector", "P2PConnector"}
    ):
        # Use physical links unless the user configured a bandwidth-sharing fabric.
        return PDHandoff(engine, None)
    if specification is None:
        from .legacy import validate_legacy_handoff

        validate_legacy_handoff(engine)
        return None
    if any(w.scheduler.block_manager.grouped_cache for w in engine.request_workers):
        from .grouped import GroupedPDHandoff

        return GroupedPDHandoff(engine, specification)
    return PDHandoff(engine, specification)
