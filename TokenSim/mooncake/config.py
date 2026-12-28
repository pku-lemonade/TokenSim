from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Integral, Real
from typing import Any

from TokenSim.config.validation import integer
from TokenSim.errors import ConfigurationError
from TokenSim.storage import BackendSpec, StorageBackendFactory
from TokenSim.storage.ssd import validate_plugin_selection

SUPPORTED_CONNECTORS = {
    "MooncakeConnector",
    "MooncakeStoreConnector",
    "MultiConnector",
}
SUPPORTED_MODES = {"embedded", "standalone-store"}
SUPPORTED_PROTOCOLS = {"tcp", "rdma", "nvlink", "nvmeof"}
SUPPORTED_ADMISSION_POLICIES = {"always", "never"}
SUPPORTED_EVICTION_POLICIES = {"lru", "none"}
SUPPORTED_SAVE_POLICIES = {"mooncake", "every_step", "once"}

_GB = 1 << 30


@dataclass
class MooncakeConfig:
    master_server_address: str = "default"
    tenant_id: str = "default"
    cache_prefix: str = ""
    cache_layout: str = "uniform"
    page_format: str = "slot"
    operation_profile: str | None = None
    profile_concurrency: int | None = None
    profile_mode: str = "mean"
    aggregate_tensor_parallel: bool | None = None
    mode: str = "embedded"
    allocation_strategy: str = "random"
    protocol: str = "rdma"
    global_segment_size: int = 8 * _GB
    local_buffer_size: int = 1 * _GB
    offload: BackendSpec | dict[str, Any] | None = None
    enable_offload: bool = False
    enable_lookup: bool = True
    lookup_async: bool = False
    lookup_latency_us: float = 0.0
    offload_tier: str = "ssd"
    ssd_capacity_bytes: int = 0
    ssd_read_bandwidth_bytes_per_s: float = 7 * _GB
    ssd_write_bandwidth_bytes_per_s: float = 3 * _GB
    ssd_read_latency_us: float = 100.0
    ssd_write_latency_us: float = 200.0
    replica_num: int = 1
    admission_policy: str = "always"
    eviction_policy: str = "lru"
    # "every_step" re-saves a request's prompt blocks on every scheduled step
    # (historical behavior); "once" saves each request a single time.
    save_policy: str = "mooncake"
    load_async: bool = False
    transfer_overlap: bool = False
    num_nics: int = 1
    parallel_paths: int = 1
    fixed_latency_us: float | None = None
    bandwidth_bytes_per_s: float | None = None
    memory_capacity_blocks: int | None = None
    ssd_capacity_blocks: int | None = None
    preferred_segment: str | None = None
    group_id: int = 0
    pcp_rank: int = 0
    dcp_rank: int = 0
    # Aggregate host memory available to the store and staging pools.
    host_available_bytes: int | None = None
    transfer_utilization: float = 1.0
    protocol_bandwidth_bytes_per_s: dict[str, float] = field(default_factory=dict)
    protocol_latency_us: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("master_server_address", "tenant_id", "cache_prefix"):
            value = getattr(self, name)
            if not isinstance(value, str) or (name != "cache_prefix" and not value):
                raise ConfigurationError(
                    f"{name} must be a valid store/namespace string"
                )
        if self.operation_profile is not None:
            if (
                not isinstance(self.operation_profile, str)
                or not self.operation_profile.strip()
            ):
                raise ConfigurationError("operation_profile must name a profile")
            if (self.cache_layout, self.page_format, self.mode, self.protocol) != (
                "grouped",
                "slot",
                "embedded",
                "rdma",
            ):
                raise ConfigurationError(
                    "Mooncake operation profiles require embedded RDMA and grouped slot pages"
                )
            if (
                self.fixed_latency_us is not None
                or self.bandwidth_bytes_per_s is not None
                or self.protocol_latency_us
                or self.protocol_bandwidth_bytes_per_s
                or self.num_nics != 1
                or self.parallel_paths != 1
                or self.transfer_utilization != 1
            ):
                raise ConfigurationError(
                    "Mooncake operation profiles include transport timing"
                )
            integer(self.profile_concurrency, "profile_concurrency", minimum=1)
            if self.profile_mode not in ("mean", "sample"):
                raise ConfigurationError("profile_mode must be mean or sample")
        elif self.profile_concurrency is not None or self.profile_mode != "mean":
            raise ConfigurationError(
                "profile_concurrency and profile_mode require operation_profile"
            )
        if self.cache_layout not in {"uniform", "grouped"}:
            raise ConfigurationError("cache_layout must be uniform or grouped")
        if self.page_format not in ("slot", "compact"):
            raise ConfigurationError("page_format must be slot or compact")
        if self.cache_layout == "uniform" and self.page_format != "slot":
            raise ConfigurationError("compact pages require grouped KV")
        if self.aggregate_tensor_parallel is not None and not isinstance(
            self.aggregate_tensor_parallel, bool
        ):
            raise ConfigurationError("aggregate_tensor_parallel must be a boolean")
        if self.cache_layout == "grouped" and self.aggregate_tensor_parallel:
            raise ConfigurationError("aggregate_tensor_parallel requires uniform cache")
        if self.mode not in SUPPORTED_MODES:
            raise ConfigurationError(
                f"unsupported Mooncake mode {self.mode!r}; expected one of "
                + f"{sorted(SUPPORTED_MODES)}"
            )
        if self.allocation_strategy not in ("random", "local_first"):
            raise ConfigurationError(
                "allocation_strategy must be random or local_first"
            )
        if self.allocation_strategy != "random" and (
            self.mode != "embedded" or self.cache_layout != "grouped"
        ):
            raise ConfigurationError("local_first requires grouped embedded storage")
        if self.protocol not in SUPPORTED_PROTOCOLS:
            raise ConfigurationError(
                f"unsupported Mooncake protocol {self.protocol!r}; expected one of "
                + f"{sorted(SUPPORTED_PROTOCOLS)}"
            )
        if self.offload_tier != "ssd":
            raise ConfigurationError(
                "legacy offload_tier must be ssd; select plugins with offload.backend"
            )
        if self.offload is not None:
            if not isinstance(self.enable_offload, bool):
                raise ConfigurationError("enable_offload must be a boolean")
            validate_plugin_selection(self)
            self.offload = BackendSpec.from_mapping(self.offload)
            backend = StorageBackendFactory.create(self.offload)
            if backend.capacity_bytes <= 0:
                raise ConfigurationError(
                    "enabled storage backend needs positive capacity_bytes"
                )
            self.enable_offload = True
        if self.admission_policy not in SUPPORTED_ADMISSION_POLICIES:
            raise ConfigurationError(
                "unsupported Mooncake admission_policy "
                + f"{self.admission_policy!r}; expected one of "
                + f"{sorted(SUPPORTED_ADMISSION_POLICIES)}"
            )
        if self.eviction_policy not in SUPPORTED_EVICTION_POLICIES:
            raise ConfigurationError(
                "unsupported Mooncake eviction_policy "
                + f"{self.eviction_policy!r}; expected one of "
                + f"{sorted(SUPPORTED_EVICTION_POLICIES)}"
            )
        if self.save_policy not in SUPPORTED_SAVE_POLICIES:
            raise ConfigurationError(
                "unsupported Mooncake save_policy "
                + f"{self.save_policy!r}; expected one of "
                + f"{sorted(SUPPORTED_SAVE_POLICIES)}"
            )
        for name in (
            "global_segment_size",
            "local_buffer_size",
            "replica_num",
            "num_nics",
            "parallel_paths",
            "group_id",
            "pcp_rank",
            "dcp_rank",
            "ssd_capacity_bytes",
        ):
            value = getattr(self, name)
            minimum = 1 if name in {"replica_num", "num_nics", "parallel_paths"} else 0
            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < minimum
            ):
                raise ConfigurationError(f"{name} must be an integer >= {minimum}")
            setattr(self, name, int(value))
        for name in (
            "enable_offload",
            "enable_lookup",
            "lookup_async",
            "load_async",
            "transfer_overlap",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ConfigurationError(f"{name} must be a boolean")
        _finite_number(self.lookup_latency_us, "lookup_latency_us")
        if self.lookup_latency_us and not self.lookup_async:
            raise ConfigurationError("lookup_latency_us requires lookup_async")
        if self.lookup_async and (
            self.cache_layout != "grouped" or not self.enable_lookup
        ):
            raise ConfigurationError(
                "lookup_async requires enabled grouped Mooncake lookup"
            )
        if self.transfer_overlap and not self.load_async:
            raise ConfigurationError("transfer_overlap requires load_async")
        for name in (
            "ssd_read_bandwidth_bytes_per_s",
            "ssd_write_bandwidth_bytes_per_s",
            "ssd_read_latency_us",
            "ssd_write_latency_us",
        ):
            _finite_number(getattr(self, name), name, positive="bandwidth" in name)
        for name in (
            "memory_capacity_blocks",
            "ssd_capacity_blocks",
            "host_available_bytes",
        ):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < (1 if name == "host_available_bytes" else 0)
            ):
                raise ConfigurationError(
                    f"{name} must be an integer with a valid byte/block budget"
                )
        for name in ("fixed_latency_us", "bandwidth_bytes_per_s"):
            value = getattr(self, name)
            if value is not None:
                _finite_number(value, name, positive="bandwidth" in name)
        for name in ("protocol_bandwidth_bytes_per_s", "protocol_latency_us"):
            for protocol, value in getattr(self, name).items():
                if protocol not in SUPPORTED_PROTOCOLS:
                    raise ConfigurationError(f"unknown protocol {protocol!r} in {name}")
                _finite_number(value, name, positive="bandwidth" in name)
        _finite_number(self.transfer_utilization, "transfer_utilization", positive=True)
        if self.transfer_utilization > 1:
            raise ConfigurationError("transfer_utilization must be in (0, 1]")
        if (
            self.enable_offload
            and self.offload is None
            and (
                self.ssd_capacity_blocks == 0
                or self.ssd_capacity_blocks is None
                and self.ssd_capacity_bytes == 0
            )
        ):
            raise ConfigurationError(
                "enabled SSD offload needs a positive SSD capacity"
            )


def parse_mooncake_config(value: dict[str, Any] | None = None) -> MooncakeConfig:
    raw = dict(value or {})
    if raw.get("offload") is not None:
        if (
            any(name.startswith("ssd_") for name in raw)
            or raw.get("offload_tier", "ssd") != "ssd"
        ):
            raise ConfigurationError(
                "offload plugins and legacy SSD options cannot be combined"
            )
        if raw.get("enable_offload") is False:
            raise ConfigurationError(
                "offload selects an enabled backend; remove enable_offload=false"
            )
    _normalize_size(raw, "global_segment_size", "global_segment_size_gb")
    _normalize_size(raw, "local_buffer_size", "local_buffer_size_gb")
    try:
        return MooncakeConfig(**raw)
    except (TypeError, ValueError, OverflowError, AttributeError) as error:
        raise ConfigurationError(f"invalid Mooncake configuration: {error}") from error


def validate_mooncake_connector_config(
    connector_name: str | None,
    extra_config: dict[str, Any] | None,
) -> None:
    if connector_name not in SUPPORTED_CONNECTORS:
        return
    extra_config = dict(extra_config or {})
    if connector_name == "MultiConnector":
        if set(extra_config) - {"connectors"}:
            raise ConfigurationError(
                "MultiConnector options belong to its child connectors"
            )
        children = extra_config.get("connectors", [])
        if not isinstance(children, list):
            raise ConfigurationError("MultiConnector connectors must be a list")
        for child in children:
            if not isinstance(child, dict):
                raise ConfigurationError(
                    "MultiConnector child config must be an object"
                )
            validate_mooncake_connector_config(
                child.get("kv_connector"),
                child.get("kv_connector_extra_config", {}),
            )
        return
    parse_mooncake_config(extra_config)


def _normalize_size(raw: dict[str, Any], bytes_key: str, gb_key: str) -> None:
    if bytes_key in raw:
        if gb_key in raw:
            raise ConfigurationError(f"choose either {bytes_key} or {gb_key}, not both")
        return
    if gb_key in raw:
        value = raw.pop(gb_key)
        _finite_number(value, gb_key)
        raw[bytes_key] = int(value * _GB)


def _finite_number(value, name, *, positive=False):
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or value < 0
        or positive
        and value == 0
    ):
        raise ConfigurationError(
            f"{name} must be finite and {'positive' if positive else 'nonnegative'}"
        )


def grouped_config(raw):
    c = parse_mooncake_config(raw)
    if c.cache_layout != "grouped" or c.save_policy != "mooncake":
        raise ConfigurationError(
            "grouped Mooncake storage requires cache_layout=grouped and save_policy=mooncake"
        )
    if c.enable_offload or c.replica_num != 1 or c.memory_capacity_blocks is not None:
        raise ConfigurationError(
            "native Mooncake supports single-replica DRAM byte budgets"
        )
    if not (c.load_async and c.transfer_overlap) or c.eviction_policy != "lru":
        raise ConfigurationError(
            "native Mooncake requires asynchronous transfers and LRU"
        )
    if c.protocol not in ("rdma", "tcp"):
        raise ConfigurationError("grouped Mooncake storage supports RDMA/TCP")
    if c.preferred_segment is not None:
        raise ConfigurationError("named preferred_segment requires uniform storage")
    return c
