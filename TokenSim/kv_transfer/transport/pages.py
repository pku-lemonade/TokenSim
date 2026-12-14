"""Pin and reserve paged KV once for blocking and endpoint P/D handoffs."""

from math import ceil

from TokenSim.block.ranges import MissingKV
from TokenSim.errors import ConfigurationError

from .lifecycle import EndpointHandoff


def _shards(manager):
    if hasattr(manager, "rank_managers"):
        return manager.rank_managers.values()
    return (manager,)


class UniformHandoff(EndpointHandoff):
    def __init__(self, engine, specification):
        super().__init__(engine, specification)
        for worker in engine.request_workers:
            manager = getattr(worker.scheduler, "block_manager", None)
            if manager is not None:
                manager.pd_handoff = self

    def notify(self):
        from TokenSim.scheduler.engine.messages import Task, WorkerStatus

        self._signal_change()
        for worker_id in list(self.blocked_workers):
            worker = self.engine.workers[worker_id]
            self.blocked_workers.discard(worker_id)
            if worker.status == WorkerStatus.WAITING and worker.scheduler.waiting:
                worker.status = WorkerStatus.RUNNING
                self.engine.send_task(worker, Task.STEP)

    def _begin(self, req, sender, target, **state):
        source = getattr(sender.scheduler, "block_manager", None)
        destination = getattr(target.scheduler, "block_manager", None)
        count = ceil(req.context_len / target.block_size)
        pinned = []
        try:
            if destination is not None and (
                count + destination.watermark_blocks > destination.num_total_gpu_blocks
            ):
                raise ConfigurationError(
                    "P/D handoff cannot fit one request at its receiver"
                )
            if source is not None:
                for shard in _shards(source):
                    for index, block in enumerate(shard.block_table.get_blocks(req.id)):
                        shard.gpu_allocator.acquire(block)
                        pinned.append((index, shard.gpu_allocator, block))
                source.commit_finished_cache(req)
                source.release_request_blocks(req)
            sender.connector.on_request_released(req)
            self._start(
                req,
                sender,
                target,
                pins=pinned,
                blocks=[b for _, _, b in pinned],
                reserved=0,
                count=count,
                **state,
            )
        except Exception:
            for _, allocator, block in pinned:
                allocator.free(block)
            if source is not None and source.block_table.get_num_blocks(req.id):
                source.release_request_blocks(req)
            req.owner_worker_ids.clear()
            raise

    def _reserve(self, job):
        req = job["request"]
        target = job["target"]
        manager = getattr(target.scheduler, "block_manager", None)
        self._record(job, "receiver_wait")
        if manager is not None:
            while not req.cancel_requested and not manager.can_allocate(req):
                yield self.changed
        if req.cancel_requested:
            self._finish_cancel(job)
            return False
        missing = MissingKV(self.engine.model_spec, req.num_computed_tokens)
        job["missing"] = missing
        # Pin hits before allocating misses. The sampled next token needs
        # capacity but has no computed KV rows to send yet.
        size = target.block_size
        reused = 0
        blocks = ()
        if manager is not None:
            reused = manager.allocate(req)
            job["reserved"] = job["count"]
            blocks = manager.block_table.get_blocks(req.id)
        needed = {}
        for index, start in enumerate(range(0, req.num_computed_tokens, size)):
            prior = None
            if start < reused:
                copy = blocks[index].decode_copy
                prior = copy.end if copy else 0
            stop = min(start + size, req.num_computed_tokens)
            if missing.add(start, stop, resident_end=prior):
                needed[index] = None
        job["indices"] = tuple(needed)
        job["reused"] = reused // size
        # Release source pages that will not participate in this transfer.
        pins = []
        for index, allocator, block in job["pins"]:
            if index in needed:
                pins.append((index, allocator, block))
            else:
                allocator.free(block)
        if len(pins) != len(job["pins"]):
            job["pins"] = pins
            job["blocks"] = [block for _, _, block in pins]
            if self.blocked_workers:
                self.notify()
        return True

    def _complete(self, job, byte_count):
        req = job["request"]
        self._unpin(job)
        if req.cancel_requested:
            self._finish_cancel(job)
            return
        if job["reserved"]:
            destination = job["target"].scheduler.block_manager
            coverage = job["missing"].coverage
            destination.commit_input_cache(req)
            if any(coverage.windows):
                for shard in _shards(destination):
                    blocks = shard.block_table.get_blocks(req.id)
                    for i, block in enumerate(blocks[: len(req.input_cache_keys)]):
                        if i >= job["reused"] or (
                            block.decode_copy and block.decode_copy.end > coverage.end
                        ):
                            block.decode_copy = coverage
        self._deliver(job, byte_count)

    def _unpin(self, job):
        for _, allocator, block in job["pins"]:
            allocator.free(block)
        job["pins"] = []
        job["blocks"] = []

    def _release_destination(self, job):
        req = job["request"]
        scheduler = job["target"].scheduler
        destination = getattr(scheduler, "block_manager", None)
        reserved = job["reserved"]
        if destination is not None:
            if reserved:
                destination.release_request_blocks(req)
            else:
                destination.forget_request(req.id)
            scheduler.loaded_waiting = [
                r for r in scheduler.loaded_waiting if r.id != req.id
            ]
        return {"receiver_reserved_blocks": reserved}
