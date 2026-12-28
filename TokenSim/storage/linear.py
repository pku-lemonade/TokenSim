"""Directional media estimates for DRAM and SSD backends."""

from dataclasses import asdict, dataclass

from TokenSim.config.validation import integer, number

from .interfaces import IOCost, IORequest


@dataclass(frozen=True)
class LinearConfig:
    capacity_bytes: int
    read_bandwidth_bytes_per_s: float
    write_bandwidth_bytes_per_s: float
    read_latency_us: float
    write_latency_us: float

    def __post_init__(self):
        object.__setattr__(
            self,
            "capacity_bytes",
            integer(self.capacity_bytes, "backend capacity_bytes"),
        )
        for direction in ("read", "write"):
            for suffix in ("bandwidth_bytes_per_s", "latency_us"):
                name = f"{direction}_{suffix}"
                value = number(
                    getattr(self, name),
                    f"backend {name}",
                    positive=suffix.startswith("bandwidth"),
                )
                object.__setattr__(self, name, float(value))


class LinearBackend:
    """A fixed access latency and a byte rate for each direction."""

    kind: str
    config_type: type[LinearConfig]

    def __init__(self, config):
        self.config = self.config_type(**config)

    @property
    def capacity_bytes(self):
        return self.config.capacity_bytes

    def estimate_io(self, request: IORequest) -> IOCost:
        if not request.nbytes:
            return IOCost(0.0)
        direction = request.operation
        return IOCost(
            getattr(self.config, f"{direction}_latency_us") / 1e6
            + request.nbytes
            / getattr(self.config, f"{direction}_bandwidth_bytes_per_s")
        )

    def describe(self):
        return {"kind": self.kind, **asdict(self.config)}


@dataclass(frozen=True)
class DRAMConfig(LinearConfig):
    read_bandwidth_bytes_per_s: float = 100e9
    write_bandwidth_bytes_per_s: float = 100e9
    read_latency_us: float = 1.0
    write_latency_us: float = 1.0


class DRAMBackend(LinearBackend):
    kind = "dram"
    config_type = DRAMConfig
