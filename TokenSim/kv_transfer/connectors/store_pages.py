"""Grouped DRAM pages and queued asynchronous transfers for Mooncake storage.

Reference contract: vLLM Mooncake store worker/coordinator at 30f5c01d4ebb.
This models complete retained group pages, readiness and DMA ownership;
it does not run the Mooncake C++ service or a model server.
"""

from TokenSim.errors import ConfigurationError
from TokenSim.kv_transfer.storage.pages import L3View
from TokenSim.mooncake.config import grouped_config
from TokenSim.mooncake.metrics import MooncakeStats
from TokenSim.mooncake.service import get_mooncake_service

from .grouped_offload import AsyncOffloadConnector


class PageStore(AsyncOffloadConnector):
    """Direct asynchronous access to a shared Mooncake L3 service."""

    name = "MooncakeStoreConnector"

    def __init__(self, config, cache_config):
        super().__init__(config, cache_config)
        self.store_config = grouped_config(config.kv_connector_extra_config)
        self.mooncake_stats = MooncakeStats()

    def bind_runtime(self, worker):
        c = self.store_config
        if worker.parallel_config.pipeline_parallel_size != 1:
            raise ConfigurationError("native Mooncake currently supports PP1")
        self.bind_host(worker, c.transfer_utilization)
        self.service = get_mooncake_service(c, owner=worker.env, contributor=worker)
        self.service.clients.append(self)
        self.store = L3View(
            self.service.store,
            self.service.namespace(worker, c),
            allocation_unit=(
                self.manager.layout.physical_slot_bytes
                if c.page_format == "slot"
                else None
            ),
        )

    def _copy(self, kind, pages):
        host = self.read_link if kind == "read" else self.write_link
        yield from self.service.transfer(self.worker, kind, pages, host=host)

    @property
    def budget_bytes(self):
        return self.service.budget_bytes

    def probe(self, req, local_plan):
        if self.config.kv_role == "kv_producer" or not self.store_config.enable_lookup:
            return local_plan.hit_tokens, ()
        boundary, hits = super().probe(req, local_plan)
        self.mooncake_stats.get_count += 1
        self.mooncake_stats.cache_query_tokens += max(
            0, req.context_len - local_plan.hit_tokens
        )
        self.mooncake_stats.local_gpu_hit_tokens += local_plan.hit_tokens
        if hits:
            self.mooncake_stats.store_hit_count += 1
            self.mooncake_stats.memory_tier_hit_count += 1
            self.mooncake_stats.mooncake_memory_hit_tokens += max(
                0, boundary - local_plan.hit_tokens
            )
        else:
            self.mooncake_stats.store_miss_count += 1
        return boundary, hits

    def _queue_write(self, group, index, block, req):
        if self.store_config.admission_policy == "always":
            before = self.service.store.evictions
            pending = len(self.pending_writes)
            super()._queue_write(group, index, block, req)
            self.mooncake_stats.eviction_count += self.service.store.evictions - before
            if len(self.pending_writes) > pending:
                self.mooncake_stats.admission_count += 1

    def begin_load(self, req, boundary, hits):
        transfer = super().begin_load(req, boundary, hits)
        self._refresh_pending_jobs()
        return transfer

    def submit_save(self):
        transfer = super().submit_save()
        self._refresh_pending_jobs()
        return transfer

    def notify(self):
        self._refresh_pending_jobs()
        super().notify()

    def _refresh_pending_jobs(self):
        self.mooncake_stats.pending_async_jobs = len(self.loads) + self.write_jobs

    def _record_transfer(self, **values):
        super()._record_transfer(**values)
        kind = values["kind"]
        if kind == "save":
            self.mooncake_stats.put_count += 1
        self.mooncake_stats.record_transfer(
            bytes_=values["bytes_"],
            latency=values["latency"],
            kind=f"store_{kind}",
            blocking_latency=values.get(
                "blocking_latency", values["latency"] if kind == "load" else 0.0
            ),
        )

    def _transfer_bytes(self, pages):
        return sum(page.bytes for page in pages)

    def describe(self):
        return {
            "backend": self.name,
            "async_offload": True,
            "shared_l3": self.service.describe(),
            "service_scope": "environment master-shared DRAM; compatible engines and DP replicas",
            "key_scope": "model/layout/TP/PP + group/complete salted prefix/subslot; DP excluded",
            "runtime_budget_shared_bytes": self.service.budget_bytes,
            "staging_bytes": self.service.staging_bytes,
            "storage": self.store.describe(),
            "read": self.read_link.describe(),
            "write": self.write_link.describe(),
            "loading_requests": len(self.loads),
            "write_jobs": self.write_jobs,
            "save_scope": "newly computed complete retained group pages; duplicate writes suppressed",
            "deployment_mode": self.store_config.mode,
            "page_format": self.store_config.page_format,
        }
