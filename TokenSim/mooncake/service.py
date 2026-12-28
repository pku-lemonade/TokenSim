from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

from TokenSim.config.kv_transfer_config import KVTransferConfig
from TokenSim.errors import ConfigurationError
from TokenSim.kv_transfer.storage.l3 import L3Service, shared_l3
from TokenSim.kv_transfer.storage.native import NativePageStore
from TokenSim.mooncake.config import MooncakeConfig, parse_mooncake_config
from TokenSim.mooncake.embedded import EmbeddedPool, node_of
from TokenSim.mooncake.profile import OperationProfile
from TokenSim.mooncake.store import MooncakeStore
from TokenSim.mooncake.transfer_engine import TransferEngineSimulator
from TokenSim.storage import StorageBackendFactory


@dataclass(frozen=True)
class _Contribution:
    worker: object
    pool_bytes: int
    staging_bytes: int


class MooncakeService(L3Service):
    """A Mooncake master combines contributed segments or a fixed store pool."""

    def __init__(self, env, config, contributor, *, block_bytes=None, ranks=1):
        self.config = config
        self._contributors: dict[int, _Contribution] = {}
        self.staging_bytes = 0
        self._rank_segments = (
            config.mode == "embedded" and config.memory_capacity_blocks is None
        )
        network = self.embedded = None
        if block_bytes is None:
            if config.memory_capacity_blocks is not None:
                raise ConfigurationError(
                    "A Mooncake block budget requires a uniform block size"
                )
            if config.mode == "standalone-store":
                network = TransferEngineSimulator(config).network()
            else:
                engine = getattr(contributor, "engine", None)
                seed = getattr(getattr(engine, "config", None), "random_seed", 0)
                self.embedded = EmbeddedPool(env, config, seed)
            store = NativePageStore(
                config.global_segment_size,
                scope="mooncake:shared-dram",
                placement=self.embedded,
            )
        else:
            store = MooncakeStore(config, block_bytes)
        super().__init__(env, store, network=network)
        self.profile = (
            OperationProfile.load(config.operation_profile, config.profile_concurrency)
            if config.operation_profile
            else None
        )
        self.register(contributor, config, ranks=ranks)

    def attach(self, client, settings):
        options = super().attach(client, settings)
        if settings.page_format == "slot":
            options["allocation_unit"] = client.manager.layout.physical_slot_bytes
        if self.embedded:
            options["origin"] = node_of(client.worker)
        return options

    def describe(self):
        if isinstance(self.store, MooncakeStore):
            result = dict(storage=self.store.describe())
            state = getattr(self, "uniform_queue_state", None)
            if state is not None:
                result["backend_queue"] = state.describe()
        else:
            result = super().describe()
        result.update(mode=self.config.mode, staging_bytes=self.staging_bytes)
        if self.embedded:
            result["embedded"] = self.embedded.describe()
        if self.profile:
            result["profile"] = dict(
                device=self.profile.device,
                concurrency=self.profile.concurrency,
                mode=self.config.profile_mode,
                bytes_per_key=self.profile.bytes_per_key,
                fitted_runs=self.profile.sources,
            )
        return result

    def _network(self, client, kind, pages, size):
        if self.embedded:
            yield from self.embedded.transfer(client.store.origin, kind, pages)
        else:
            yield from super()._network(client, kind, pages, size)

    def _serve(self, client, kind, pages, size, host):
        transport = super()._serve(client, kind, pages, size, host)
        if host is None and self.profile is None:
            # Staged L2 copies have their own cost and accounting boundary.
            yield from transport
            return
        operation = "load_get" if kind == "read" else "save_put"
        yield from self.call(client, operation, len(pages), size, transport=transport)

    def call(self, client, operation, keys, size=0, *, transport=None):
        delay = 0.0
        if self.profile:
            quantile = client.streams[operation].random() if client.streams else None
            delay = self.profile.seconds(operation, keys, quantile)
            yield self.env.timeout(delay)
        elif transport is not None:
            started = self.env.now
            yield from transport
            delay = self.env.now - started
        client.mooncake_stats.record_operation(operation, keys, size, delay)

    def register(self, worker, config, *, ranks=1):
        if (
            self.profile
            and worker is not None
            and (
                self.profile.device != worker.device.device_id
                or self.profile.bytes_per_key
                != worker.scheduler.block_manager.layout.physical_slot_bytes
            )
        ):
            raise ConfigurationError(
                "Mooncake profile device or physical slot size does not match this worker"
            )
        # A standalone pool or explicit block budget is fixed. Only embedded
        # byte budgets grow with each rank, but every rank needs staging.
        contribution = _Contribution(
            worker,
            ranks * config.global_segment_size if self._rank_segments else 0,
            ranks * config.local_buffer_size,
        )
        previous = self._contributors.get(id(worker))
        if previous is not None:
            if contribution != previous:
                raise ConfigurationError(
                    "one rank cannot contribute different capacities to a Mooncake master"
                )
            return
        capacity = self.capacity_bytes
        if self._rank_segments:
            capacity = contribution.pool_bytes + (capacity if self._contributors else 0)
        staging = self.staging_bytes + contribution.staging_bytes
        limit = self.config.host_available_bytes
        if limit is not None and capacity + staging > limit:
            raise ConfigurationError(
                "shared Mooncake pool and staging exceed available host DRAM"
            )
        if self.embedded:
            self.embedded.register(worker, contribution.pool_bytes)
        self._contributors[id(worker)] = contribution
        self.staging_bytes = staging
        if isinstance(self.store, MooncakeStore):
            self.store.memory_capacity_bytes = capacity
        else:
            self.store.capacity_bytes = capacity

    @property
    def capacity_bytes(self):
        if isinstance(self.store, MooncakeStore):
            return self.store.memory_capacity_bytes
        return self.store.capacity_bytes

    @property
    def budget_bytes(self):
        return self.capacity_bytes + self.staging_bytes

    def namespace(self, worker, config):
        scope = (
            config.tenant_id,
            config.cache_prefix,
            config.group_id,
            config.pcp_rank,
            config.dcp_rank,
        )
        return super().namespace(worker, scope)


def get_mooncake_service(
    kv_config: KVTransferConfig | MooncakeConfig,
    *,
    block_bytes: int | None = None,
    extra_config: dict[str, Any] | None = None,
    owner=None,
    contributor=None,
    ranks=1,
) -> MooncakeService:
    config = (
        kv_config
        if isinstance(kv_config, MooncakeConfig)
        else parse_mooncake_config(
            extra_config
            if extra_config is not None
            else kv_config.kv_connector_extra_config
        )
    )

    def register(service):
        if contributor is not None:
            service.register(contributor, config, ranks=ranks)

    return shared_l3(
        owner,
        ("mooncake", config.master_server_address),
        (_config_fingerprint(config), block_bytes),
        lambda: MooncakeService(
            owner, config, contributor, block_bytes=block_bytes, ranks=ranks
        ),
        on_reuse=register,
    )


def _config_fingerprint(config: MooncakeConfig) -> str:
    payload = asdict(config)
    if config.offload is not None:
        payload["offload"]["config"] = StorageBackendFactory.create(
            config.offload
        ).describe()
    client_fields = [
        "tenant_id",
        "cache_prefix",
        "group_id",
        "pcp_rank",
        "dcp_rank",
        "admission_policy",
        "save_policy",
        "load_async",
        "enable_lookup",
        "lookup_async",
        "lookup_latency_us",
        "transfer_overlap",
        "local_buffer_size",
    ]
    if config.mode == "embedded":
        client_fields.append("global_segment_size")
    if config.cache_layout == "uniform":
        client_fields.extend(
            [
                "protocol",
                "num_nics",
                "parallel_paths",
                "fixed_latency_us",
                "bandwidth_bytes_per_s",
                "transfer_utilization",
                "protocol_bandwidth_bytes_per_s",
                "protocol_latency_us",
            ]
        )
    for name in client_fields:
        payload.pop(name)
    return json.dumps(payload, sort_keys=True, default=str)
