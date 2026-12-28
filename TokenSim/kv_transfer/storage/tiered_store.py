"""Two finite stores with visibility and reference ownership per physical copy."""

from TokenSim.config.validation import integer
from TokenSim.kv_transfer.storage.native import NativePageStore

from .pages import L3View, TierPage


class TieredStore(L3View):
    def __init__(self, connector, namespace):
        self.connector = connector
        options = connector.options
        stride = connector.manager.layout.physical_slot_bytes
        slot = options.mooncake is not None and options.mooncake.page_format == "slot"
        super().__init__(
            connector.service.store, namespace, allocation_unit=stride if slot else None
        )
        self.validation_owner = self
        self.local = NativePageStore(
            options.l2_bytes_per_rank - options.staging_bytes_per_rank,
            allocation_unit=stride,
            scope=f"tiered:l2:{connector.worker.id}",
            before_evict=self.before_evict,
        )
        self.one_shot = set()
        self.failed_admission_state = None
        self.stats = dict(
            l2_read_pages=0,
            l3_read_pages=0,
            promotion_pages=0,
            refused_l2_writes=0,
            selective_discard_pages=0,
        )

    @property
    def used_bytes(self):
        return self.local.used_bytes

    @property
    def capacity_bytes(self):
        return self.local.capacity_bytes

    def lookup(self, key, *, touch=True):
        local = self.local.lookup(key, touch=touch)
        if local is not None:
            return TierPage(key, local, self.local, 2)
        return super().lookup(key, touch=touch)

    def reserve_remote(self, key, size):
        page = super().reserve_write(key, size)
        if page is None and self.remote_key(key) not in self.remote.pages:
            self.connector.refused_l3_writes += 1
        return page

    def reserve_write(self, key, size):
        integer(size, "payload_bytes", minimum=1)
        if key in self.local.pages:
            return None
        if self.failed_admission_state == self._admission_state():
            self.stats["refused_l2_writes"] += 1
            return None
        local = self.local.reserve_write(key, size)
        if local is None:
            self.failed_admission_state = self._admission_state()
            self.stats["refused_l2_writes"] += 1
            return None
        return TierPage(key, local, self.local, 2)

    def _admission_state(self):
        return (
            self.local.mutation_version,
            self.remote.mutation_version,
            self.local.capacity_bytes,
            self.remote.capacity_bytes,
        )

    def abort_write(self, view):
        super().abort_write(view)
        if view.tier == 2:
            self.one_shot.discard(view.key)

    def acquire(self, view):
        super().acquire(view)
        self.stats[f"l{view.tier}_read_pages"] += 1

    def excluded(self, key):
        return (
            self.connector.options.write_policy == "selective_write_back"
            and key in self.one_shot
        )

    def _forget_local(self, key):
        if self.excluded(key) and not self.has_remote(key):
            self.stats["selective_discard_pages"] += 1
        self.one_shot.discard(key)

    def before_evict(self, page):
        options = self.connector.options
        if (
            options.write_policy in ("write_back", "selective_write_back")
            and not self.has_remote(page.key)
            and not self.excluded(page.key)
        ):
            # Preserve the source on either a pending flush or a refused write.
            self.connector.enqueue_flush(page, evict=options.watermark_eviction)
            return False
        self._forget_local(page.key)
        return True

    def pressure_flush(self):
        options = self.connector.options
        if options.write_policy not in ("write_back", "selective_write_back"):
            return
        if self.local.used_bytes < options.high_watermark * self.local.capacity_bytes:
            return
        evict = options.watermark_eviction
        budget = (
            self.local.used_bytes
            - options.low_watermark * self.local.capacity_bytes
            - self.connector.pending_eviction_bytes
            if evict
            else (options.high_watermark - options.low_watermark)
            * self.local.capacity_bytes
        )
        if budget <= 0:
            return
        for key in list(self.local.lru):
            page = self.local.pages[key]
            if not page.ready or page.references:
                continue
            one_shot = self.excluded(key)
            size = page.bytes
            if evict and (one_shot or self.has_remote(key)):
                if self.drop_local(page):
                    budget -= size
            elif not one_shot and self.connector.enqueue_flush(page, evict=evict):
                budget -= size
            if budget <= 0:
                break

    def drop_local(self, page):
        if not self.local.discard(page):
            return False
        self._forget_local(page.key)
        return True

    def promote(self, view):
        if not self.connector.options.promote_reads:
            return
        local = self.local.reserve_write(view.key, view.page.payload_bytes)
        if local is not None:
            self.local.finish_write(local)
            self.stats["promotion_pages"] += 1

    def missing_bytes(self):
        return sum(
            p.payload_bytes
            for k, p in self.local.pages.items()
            if p.ready and not self.has_remote(k)
        )

    def validate(self):
        self.local.validate()
        self.remote.validate()
        return True

    def validate_drained(self):
        self.local.validate_drained()
        self.remote.validate_drained()

    def describe(self):
        return dict(
            l2=self.local.describe(),
            l3=self.remote.describe(),
            l3_missing_payload_bytes=self.missing_bytes(),
            **self.stats,
        )
