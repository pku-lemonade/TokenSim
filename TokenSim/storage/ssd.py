"""SSD defaults and adaptation of legacy Mooncake options."""

from dataclasses import dataclass, fields

from TokenSim.errors import ConfigurationError

from .linear import LinearBackend, LinearConfig

GIB = 1 << 30


@dataclass(frozen=True)
class SSDConfig(LinearConfig):
    capacity_bytes: int = 0
    read_bandwidth_bytes_per_s: float = 7 * GIB
    write_bandwidth_bytes_per_s: float = 3 * GIB
    read_latency_us: float = 100.0
    write_latency_us: float = 200.0


class SSDBackend(LinearBackend):
    kind = "ssd"
    config_type = SSDConfig


def legacy_ssd_backend(config, block_bytes):
    capacity = (
        config.ssd_capacity_bytes
        if config.ssd_capacity_blocks is None
        else config.ssd_capacity_blocks * block_bytes
    )
    return SSDBackend(
        {
            "capacity_bytes": capacity,
            "read_bandwidth_bytes_per_s": config.ssd_read_bandwidth_bytes_per_s,
            "write_bandwidth_bytes_per_s": config.ssd_write_bandwidth_bytes_per_s,
            "read_latency_us": config.ssd_read_latency_us,
            "write_latency_us": config.ssd_write_latency_us,
        }
    )


def validate_plugin_selection(config):
    if config.ssd_capacity_blocks is not None or any(
        getattr(config, f"ssd_{item.name}") != item.default
        for item in fields(SSDConfig)
    ):
        raise ConfigurationError(
            "offload plugins and legacy SSD options cannot be combined"
        )


def legacy_ssd_profile(config):
    return {
        "tier": "ssd",
        "memory_capacity_blocks": config.memory_capacity_blocks,
        "ssd_capacity_blocks": config.ssd_capacity_blocks,
        "ssd_capacity_bytes": config.ssd_capacity_bytes,
        "ssd_read_bandwidth_bytes_per_s": config.ssd_read_bandwidth_bytes_per_s,
        "ssd_write_bandwidth_bytes_per_s": config.ssd_write_bandwidth_bytes_per_s,
        "ssd_read_latency_us": config.ssd_read_latency_us,
        "ssd_write_latency_us": config.ssd_write_latency_us,
        "write_blocking": True,
        "write_persistence": "blocking",
    }
