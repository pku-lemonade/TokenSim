from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from TokenSim.config.validation import number
from TokenSim.errors import ConfigurationError
from TokenSim.hardware._yaml import finite_number, load_yaml_mapping, require


@dataclass(frozen=True)
class LinkClass:
    """A class of physical link between two endpoints.

    ``bandwidth_per_direction_bytes_per_s`` is the *per-endpoint injection*
    bandwidth in one direction. For switched fabrics that aggregate several
    lanes (NVLink through NVSwitch) it is the aggregate a single device can
    push into the fabric; for direct point-to-point links (Groq C2C, PCIe) it
    is one link.
    """

    link_id: str
    display_name: str
    bandwidth_per_direction_bytes_per_s: float
    latency_us: float
    duplex: str = "full"
    source_id: str = "unspecified"
    grade: str = "A"
    # Message size at which a streaming transfer reaches half of the peak
    # bandwidth; models the fixed-cost ramp seen in nccl-tests curves.
    half_bandwidth_bytes: float = 1 << 20
    # Fraction of peak per-direction bandwidth a well-tuned collective reaches
    # at large messages (nccl-tests busbw / link peak). Default from public
    # nccl-tests results; re-fit per link with ``operator_data.cli calibrate``.
    collective_efficiency: float = 0.5
    notes: str = ""
    bandwidth_scope: str = "link"

    def __post_init__(self) -> None:
        if self.bandwidth_scope not in {"link", "endpoint"}:
            raise ConfigurationError(
                f"link {self.link_id!r}: bandwidth_scope must be link or endpoint"
            )
        if self.duplex not in {"full", "half"}:
            raise ConfigurationError(
                f"link {self.link_id!r}: duplex must be full or half"
            )
        context = f"link {self.link_id!r}"
        number(
            self.bandwidth_per_direction_bytes_per_s,
            f"{context}: bandwidth",
            positive=True,
        )
        number(self.latency_us, f"{context}: latency_us")
        number(self.half_bandwidth_bytes, f"{context}: half_bandwidth_bytes")
        number(
            self.collective_efficiency,
            f"{context}: collective_efficiency",
            positive=True,
            maximum=1,
        )

    def efficiency(self, message_bytes: float) -> float:
        """Fraction of peak bandwidth achievable for a message of this size."""
        if message_bytes <= 0:
            return 1.0
        return message_bytes / (message_bytes + self.half_bandwidth_bytes)

    def transfer_us(self, message_bytes: float, streams: int = 1) -> float:
        """Point-to-point time for one message using ``streams`` parallel links."""
        if message_bytes <= 0:
            return 0.0
        bandwidth = self.bandwidth_per_direction_bytes_per_s * max(1, streams)
        return (
            self.latency_us
            + message_bytes / (bandwidth * self.efficiency(message_bytes)) * 1e6
        )

    def analytical_transfer_us(
        self, message_bytes: float, *, oversubscription: float = 1.0
    ) -> float:
        """AF v1 pure alpha-beta service; legacy efficiency consumers stay intact."""
        if not math.isfinite(oversubscription) or oversubscription < 1:
            raise ConfigurationError("oversubscription must be finite and at least one")
        if message_bytes <= 0:
            return 0.0
        return (
            self.latency_us
            + message_bytes
            * oversubscription
            / self.bandwidth_per_direction_bytes_per_s
            * 1e6
        )

    @classmethod
    def from_mapping(cls, link_id: str, raw: Mapping[str, Any]) -> "LinkClass":
        context = f"link {link_id!r}"
        return cls(
            link_id=link_id,
            display_name=str(raw.get("display_name", link_id)),
            bandwidth_per_direction_bytes_per_s=finite_number(
                require(raw, "bandwidth_per_direction_bytes_per_s", context),
                "bandwidth_per_direction_bytes_per_s",
                context,
            ),
            latency_us=finite_number(
                raw.get("latency_us", 0.0), "latency_us", context, allow_zero=True
            ),
            duplex=str(raw.get("duplex", "full")),
            source_id=str(raw.get("source_id", "unspecified")),
            grade=str(raw.get("grade", "A")).upper(),
            half_bandwidth_bytes=finite_number(
                raw.get("half_bandwidth_bytes", 1 << 20),
                "half_bandwidth_bytes",
                context,
                allow_zero=True,
            ),
            collective_efficiency=finite_number(
                raw.get("collective_efficiency", 0.5), "collective_efficiency", context
            ),
            notes=str(raw.get("notes", "")),
            bandwidth_scope=str(raw.get("bandwidth_scope", "link")),
        )


class LinkCatalog:
    def __init__(self, links: Iterable[LinkClass] = ()) -> None:
        self._links: dict[str, LinkClass] = {}
        for link in links:
            self.add(link)

    def add(self, link: LinkClass) -> None:
        if link.link_id in self._links:
            raise ConfigurationError(f"duplicate link_id {link.link_id!r}")
        self._links[link.link_id] = link

    @classmethod
    def load(cls, path: str | Path) -> "LinkCatalog":
        document = load_yaml_mapping(path)
        links = document.get("links")
        if not isinstance(links, Mapping) or not links:
            raise ConfigurationError(f"{path}: links must be a non-empty mapping")
        return cls(
            LinkClass.from_mapping(str(link_id), raw) for link_id, raw in links.items()
        )

    def get(self, link_id: str) -> LinkClass:
        try:
            return self._links[link_id]
        except KeyError as exc:
            raise ConfigurationError(
                f"unknown link class {link_id!r}; known links: {sorted(self._links)}"
            ) from exc

    def __contains__(self, link_id: object) -> bool:
        return link_id in self._links

    def __iter__(self):
        return iter(self._links.values())

    def __len__(self) -> int:
        return len(self._links)
