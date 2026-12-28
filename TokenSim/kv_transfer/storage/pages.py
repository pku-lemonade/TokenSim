"""Translate between GPU page keys and physical copies in external stores."""

from dataclasses import dataclass

from .native import NativePageStore, StoredPage


@dataclass(frozen=True, slots=True)
class TierPage:
    key: tuple
    page: StoredPage
    backing: NativePageStore
    tier: int

    @property
    def bytes(self):
        return self.page.bytes


class L3View:
    """Keep rank and layout isolation at the boundary of a shared page pool."""

    def __init__(self, remote, namespace, *, allocation_unit=None, origin=None):
        self.remote = remote
        self.namespace = namespace
        self.origin = origin
        self.allocation_unit = allocation_unit
        self.validation_owner = remote

    def remote_key(self, key):
        return self.namespace, key

    def has_remote(self, key):
        page = self.remote.pages.get(self.remote_key(key))
        return page is not None and page.ready

    def lookup(self, key, *, touch=True):
        page = self.remote.lookup(self.remote_key(key), touch=touch)
        return TierPage(key, page, self.remote, 3) if page is not None else None

    def reserve_write(self, key, size):
        page = self.remote.reserve_write(
            self.remote_key(key),
            size,
            allocation_bytes=self.allocation_unit,
            origin=self.origin,
        )
        return TierPage(key, page, self.remote, 3) if page is not None else None

    def finish_write(self, view):
        view.backing.finish_write(view.page)

    def abort_write(self, view):
        view.backing.abort_write(view.page)

    def acquire(self, view):
        view.backing.acquire(view.page)

    def release(self, view):
        view.backing.release(view.page)

    @property
    def used_bytes(self):
        return self.remote.used_bytes

    @property
    def capacity_bytes(self):
        return self.remote.capacity_bytes

    def validate(self):
        return self.remote.validate()

    def describe(self):
        return self.remote.describe()
