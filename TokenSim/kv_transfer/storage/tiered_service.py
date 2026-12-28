"""Build the configured remote service independently of L2 policy."""

from dataclasses import asdict, dataclass

from TokenSim.mooncake.service import get_mooncake_service
from TokenSim.storage import IOCost

from .l3 import L3Service, shared_l3
from .native import NativePageStore


@dataclass(frozen=True)
class LinearMedium:
    backend: str
    capacity_bytes: int
    backend_bytes_per_second: float
    backend_latency_us: float
    utilization: float

    def estimate_io(self, request):
        return IOCost(
            self.backend_latency_us / 1e6
            + request.nbytes / (self.backend_bytes_per_second * self.utilization)
        )

    def describe(self):
        return asdict(self)


def shared_service(worker, options):
    if options.mooncake is not None:
        return get_mooncake_service(
            options.mooncake, owner=worker.env, contributor=worker
        )
    medium = LinearMedium(
        options.backend,
        options.l3_bytes,
        options.backend_bytes_per_second,
        options.backend_latency_us,
        options.transfer_utilization,
    )
    network = dict(
        bandwidth_bytes_per_s=options.network_bytes_per_second,
        latency_us=options.network_latency_us,
        utilization=options.transfer_utilization,
    )
    return shared_l3(
        worker.env,
        ("tiered", options.l3_name),
        (medium, network, options.read_priority),
        lambda: L3Service(
            worker.env,
            NativePageStore(options.l3_bytes, scope=f"tiered:{options.l3_name}"),
            network=network,
            medium=medium,
            read_priority=options.read_priority,
        ),
    )
