"""One Mooncake connector interface with explicit cache-layout configuration."""

from .base import BaseKVConnector
from .block_store.core import BlockStore
from .store_pages import PageStore


class MooncakeStoreConnector(BaseKVConnector):
    name = "MooncakeStoreConnector"
    supports_grouped_cache = True

    def __new__(cls, config, cache_config=None):
        grouped = getattr(cache_config, "hybrid_layout", None) is not None
        storage = PageStore if grouped else BlockStore
        return storage(config, cache_config)
