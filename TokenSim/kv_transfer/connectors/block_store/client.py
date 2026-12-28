"""Uniform storage geometry, shared DRAM contribution, and prefix keys."""

from __future__ import annotations

import json
from functools import cached_property

from TokenSim.config.config import CacheConfig, KVTransferConfig
from TokenSim.errors import ConfigurationError
from TokenSim.kv_transfer.connectors.base import BaseKVConnector
from TokenSim.mooncake.config import parse_mooncake_config
from TokenSim.mooncake.metrics import MooncakeStats
from TokenSim.mooncake.pool_key import PoolKey, pool_keys_for_request
from TokenSim.mooncake.service import get_mooncake_service
from TokenSim.mooncake.transfer_engine import TransferEngineSimulator
from TokenSim.workload.request import Request


class UniformStoreClient(BaseKVConnector):
    def __init__(
        self,
        config: KVTransferConfig,
        cache_config: CacheConfig | None = None,
    ) -> None:
        super().__init__(config, cache_config)
        self.block_bytes = 1
        self.block_size = 1
        self.model_name = "unknown"
        self.rank_info = None
        if cache_config is not None:
            self.block_size = int(cache_config.block_size)
            self.block_bytes = int(
                cache_config.block_size * cache_config.size_per_token
            )
            self.model_name = cache_config.model
            self.rank_info = getattr(cache_config, "rank_info", None)
        self.options = parse_mooncake_config(config.kv_connector_extra_config)
        if self.options.cache_layout != "uniform":
            raise ConfigurationError("uniform KV requires cache_layout=uniform")
        self.shard_bytes = self.block_bytes
        parallel = getattr(cache_config, "parallel_config", None)
        aggregate = self.options.aggregate_tensor_parallel
        if aggregate is None:
            # The scheduler submits one object per replica. Respect replicated KV heads.
            per_token = getattr(cache_config, "size_per_token_unsharded", None)
            if per_token and getattr(parallel, "pipeline_parallel_size", 1) == 1:
                self.block_bytes = self.block_size * per_token
        elif aggregate:
            if parallel is None or parallel.pipeline_parallel_size != 1:
                raise ConfigurationError(
                    "Aggregate TP store objects require explicit PP1 replica geometry"
                )
            self.block_bytes *= parallel.tensor_parallel_size
        if self.options.replica_num != 1:
            raise ConfigurationError(
                "uniform Mooncake storage supports a single replica"
            )
        if self.options.transfer_overlap and not self.async_offload:
            raise ConfigurationError(
                "uniform metadata timing does not support transfer_overlap; it waits for I/O completion"
            )
        self.network = TransferEngineSimulator(self.options).network()
        self.host_link = self.network_link = None
        self._bind_service()
        # "mooncake" mirrors the reference vLLM MooncakeStoreConnector
        # (ref/vllm .../kv_connector/v1/mooncake/store/); "every_step" keeps
        # the historical TokenSim behavior.
        self._aligned = self.options.save_policy == "mooncake"
        self.lookup_enabled = (
            config.kv_role != "kv_producer" and self.options.enable_lookup
        )
        self._keys_cache: dict[int, list[PoolKey]] = {}
        self._saved_request_ids: set[int] = set()

    def _bind_service(self, owner=None, contributor=None):
        self.service = get_mooncake_service(
            self.options,
            block_bytes=self.block_bytes,
            owner=owner,
            contributor=contributor,
        )
        self.mooncake_stats = MooncakeStats()
        self.service.store.register_storage_stats(self.mooncake_stats)

    def bind_runtime(self, worker):
        self._bind_service(worker.env, worker)
        self.host_link = worker.hardware_context.link(worker.device.host_link)
        self.network_link = worker.hardware_context.link(worker.nettype)
        mode = "queued" if self.async_offload else "metadata"
        existing = getattr(self.service, "uniform_io_mode", mode)
        if existing != mode:
            raise ConfigurationError(
                "A shared store cannot mix queued and metadata-only uniform clients"
            )
        self.service.uniform_io_mode = mode

    def transport_seconds(self, size):
        if not size:
            return 0.0
        host = 0.0
        bandwidth = self.network["bandwidth_bytes_per_s"]
        if self.host_link is not None:
            # Shards perform host DMA in parallel and share node injection.
            local = size * self.shard_bytes / self.block_bytes
            host = self.host_link.latency_us / 1e6 + local / (
                self.host_link.bandwidth_per_direction_bytes_per_s
                * self.options.transfer_utilization
            )
            if self.options.mode == "embedded":
                return host
            bandwidth = min(
                bandwidth,
                self.network_link.bandwidth_per_direction_bytes_per_s,
            )
        return (
            host
            + self.network["latency_us"] / 1e6
            + size / (bandwidth * self.network["utilization"])
        )

    def _match(self, req, local_tokens, now):
        keys = self._keys_for_request(req)
        start = local_tokens // self.block_size
        # The reference resolves a store prefix before subtracting the local hit.
        limit = (req.prefill_len - 1) // self.block_size if self._aligned else len(keys)
        if start >= limit:
            return ()
        hit = self.service.store.probe(keys[:limit], now=now)
        return tuple(hit.keys[start:])

    def observe_lookup(self, req, local, hits):
        if not self.lookup_enabled:
            return
        tokens = len(self._keys_for_request(req)) * self.block_size
        self.mooncake_stats.record_query(tokens, local, hits)

    def _write_objects(self, keys, *, now, initial_delay, blocks=None):
        # A shared store can have writers with different admission policies.
        return self.service.store.put_with_timing(
            keys,
            blocks=blocks,
            now=now,
            initial_delay=initial_delay,
            stats=self.mooncake_stats,
            admission_policy=self.options.admission_policy,
        )

    def _record_restore(self, keys, tokens):
        store = self.service.store
        disk = sum(
            min(self.block_size, max(0, tokens - i * self.block_size))
            for i, key in enumerate(keys)
            if store.object_tier(key) != "memory"
        )
        stats = self.mooncake_stats
        store.record_lookup(store.offload.tier if disk else "memory", stats=stats)
        stats.memory_tier_hit_count += int(0 < disk < tokens)
        stats.mooncake_disk_hit_tokens += disk
        stats.mooncake_memory_hit_tokens += tokens - disk

    def on_request_released(self, req: Request) -> None:
        self._forget_request(req.id)

    def _forget_request(self, req_id: int) -> None:
        self._keys_cache.pop(req_id, None)
        self._saved_request_ids.discard(req_id)

    @cached_property
    def store_namespace(self):
        cache = self.cache_config
        model = getattr(cache, "model_spec", None)
        parallel = getattr(cache, "parallel_config", None)
        shape = [
            self.block_size,
            self.block_bytes,
            getattr(parallel, "tensor_parallel_size", 1),
            getattr(parallel, "pipeline_parallel_size", 1),
            getattr(model, "kv_cache_dtype", None),
            getattr(model, "dtype", None),
            model.cache_signature() if model is not None else None,
        ]
        return "@layout:" + json.dumps(shape, separators=(",", ":"))

    def _keys_for_request(self, req: Request) -> list[PoolKey]:
        keys = self._keys_cache.get(req.id)
        if keys is None:
            keys = pool_keys_for_request(
                req,
                model_name=self.model_name,
                rank_info=self.rank_info,
                store_namespace=self.store_namespace,
                cache_prefix=self.options.cache_prefix,
                tenant_id=self.options.tenant_id,
                group_id=int(self.options.group_id),
                pcp_rank=int(self.options.pcp_rank),
                dcp_rank=int(self.options.dcp_rank),
            )
            self._keys_cache[req.id] = keys
        return keys
