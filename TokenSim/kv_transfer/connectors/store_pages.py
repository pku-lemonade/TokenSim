"""Grouped Mooncake access with per-request batches and asynchronous DMA."""

import random

from TokenSim.errors import ConfigurationError
from TokenSim.kv_transfer.storage.pages import L3View
from TokenSim.mooncake.config import grouped_config
from TokenSim.mooncake.metrics import MooncakeStats
from TokenSim.mooncake.profile import OPERATIONS
from TokenSim.mooncake.service import get_mooncake_service
from TokenSim.workload.session import conversation_id

from .grouped_offload import AsyncOffloadConnector


class PageStore(AsyncOffloadConnector):
    """Direct asynchronous access to a shared Mooncake L3 service."""

    name = "MooncakeStoreConnector"
    per_request_saves = True

    def __init__(self, config, cache_config):
        super().__init__(config, cache_config)
        self.store_config = grouped_config(config.kv_connector_extra_config)
        self.mooncake_stats = MooncakeStats()
        self.saving = {}
        self.lookups = {}
        self.lookup_enabled = (
            config.kv_role != "kv_producer" and self.store_config.enable_lookup
        )

    def bind_runtime(self, worker):
        c = self.store_config
        if worker.parallel_config.pipeline_parallel_size != 1:
            raise ConfigurationError("native Mooncake currently supports PP1")
        self.bind_host(worker, c.transfer_utilization)
        self.service = get_mooncake_service(c, owner=worker.env, contributor=worker)
        profile = self.service.profile
        if profile:
            if (
                profile.device != worker.device.device_id
                or profile.bytes_per_key != self.manager.layout.physical_slot_bytes
            ):
                raise ConfigurationError(
                    "Mooncake profile device or physical slot size does not match this worker"
                )
            self.streams = {}
            if c.profile_mode == "sample":
                seed = worker.engine.config.random_seed
                self.streams = {
                    op: random.Random(f"{seed}:{worker.id}:{op}") for op in OPERATIONS
                }
        self.store = L3View(**self.service.attach(self, c))

    def _copy(self, kind, pages, candidates=0):
        if (
            candidates
            and self.service.profile
            and self.store_config.admission_policy != "never"
        ):
            yield from self.service.call(self, "save_exists", candidates)
        host = self.read_link if kind == "read" else self.write_link
        yield from self.service.transfer(self, kind, pages, host=host)

    @property
    def budget_bytes(self):
        return self.service.budget_bytes

    @property
    def active_jobs(self):
        return super().active_jobs + sum(not e.processed for e in self.lookups.values())

    def defer_lookup(self, req, local_plan):
        delay = self.store_config.lookup_latency_us
        if not self.lookup_enabled or not (delay or self.saving):
            return False
        index = local_plan.hit_tokens // self.manager.block_size
        if index >= min(
            len(local_plan.input_keys), (req.context_len - 1) // self.manager.block_size
        ):
            return False
        # The first missing cumulative key proves every preceding block.
        session = conversation_id(req)
        if session is not None and any(
            scope == (req.session_key, session)
            and index < count
            and keys[index] == local_plan.input_keys[index]
            for scope, keys, count in self.saving.values()
        ):
            self.lookups.pop(req.id, None)
            return True
        if not delay:
            return False
        if req.id not in self.lookups:
            ready = self.env.timeout(delay / 1e6)
            self.lookups[req.id] = ready

            def completed(event):
                if self.lookups.get(req.id) is event:
                    self.notify()

            ready.callbacks.append(completed)
        return not self.lookups[req.id].processed

    def on_request_released(self, req):
        self.lookups.pop(req.id, None)

    def probe(self, req, local_plan):
        if not self.lookup_enabled:
            return local_plan.hit_tokens, ()
        return self.manager.plan_external_reuse(
            req, self.store, local_tokens=local_plan.hit_tokens, require_prefix=True
        )

    def observe_lookup(self, req, local, hits):
        self.lookups.pop(req.id, None)
        if self.lookup_enabled:
            self.mooncake_stats.record_query(req.context_len, local, hits)

    def loaded(self, req):
        stats = self.mooncake_stats
        stats.store_hit_count += 1
        stats.memory_tier_hit_count += 1
        stats.mooncake_memory_hit_tokens += req.external_cached_context_tokens

    def reserve_page(self, group, block, req):
        if self.store_config.admission_policy == "never":
            return None
        before = self.service.store.evictions
        page = super().reserve_page(group, block, req)
        self.mooncake_stats.eviction_count += self.service.store.evictions - before
        self.mooncake_stats.admission_count += int(page is not None)
        return page

    def submit_save(self):
        for job in self.pending_writes.values():
            req = job.request
            session = conversation_id(req)
            if session is not None and job.sources:
                keys = req.input_cache_keys
                count = min(
                    len(keys), req.num_computed_tokens // self.manager.block_size
                )
                self.saving[job] = ((req.session_key, session), keys, count)
        return super().submit_save()

    def _save(self, job):
        try:
            yield from super()._save(job)
        finally:
            self.saving.pop(job, None)

    def _record_transfer(self, **values):
        super()._record_transfer(**values)
        kind = values["kind"]
        if kind == "save":
            self.mooncake_stats.put_count += 1
        else:
            self.mooncake_stats.get_count += 1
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
            "lookup_async": self.store_config.lookup_async,
            "lookup_latency_us": self.store_config.lookup_latency_us,
            "write_jobs": self.write_jobs,
            "save_scope": "newly computed complete retained group pages; duplicate writes suppressed",
            "deployment_mode": self.store_config.mode,
            "page_format": self.store_config.page_format,
        }
