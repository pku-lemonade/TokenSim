"""Build the configured remote service independently of L2 policy."""

from TokenSim.errors import ConfigurationError
from TokenSim.mooncake.service import get_mooncake_service
from TokenSim.storage import BackendSpec, StorageBackendFactory
from TokenSim.storage.linear import DRAMBackend
from TokenSim.storage.ssd import SSDBackend

from .l3 import L3Service, shared_l3
from .native import NativePageStore


def _medium(options):
    config = options.backend_config
    if config is None:
        # The original scalar overrides apply to both directions, before utilization.
        defaults = (
            DRAMBackend.defaults if options.backend == "dram" else SSDBackend.defaults
        )
        config = {}
        for direction in ("read", "write"):
            rate = f"{direction}_bandwidth_bytes_per_s"
            config[rate] = (
                options.backend_bytes_per_second or defaults[rate]
            ) * options.transfer_utilization
            if options.backend_latency_us is not None:
                config[f"{direction}_latency_us"] = options.backend_latency_us
    spec = BackendSpec(options.backend, dict(config, capacity_bytes=options.l3_bytes))
    backend = StorageBackendFactory.create(spec)
    if backend.capacity_bytes != options.l3_bytes:
        raise ConfigurationError("L3 media capacity must match l3_bytes")
    return backend


def shared_service(worker, options):
    if options.mooncake is not None:
        return get_mooncake_service(
            options.mooncake, owner=worker.env, contributor=worker
        )
    medium = _medium(options)
    network = dict(
        bandwidth_bytes_per_s=options.network_bytes_per_second,
        latency_us=options.network_latency_us,
        utilization=options.transfer_utilization,
    )
    return shared_l3(
        worker.env,
        ("tiered", options.l3_name),
        (options.backend, medium.describe(), network, options.read_priority),
        lambda: L3Service(
            worker.env,
            NativePageStore(medium.capacity_bytes, scope=f"tiered:{options.l3_name}"),
            network=network,
            medium=medium,
            read_priority=options.read_priority,
        ),
    )
