"""Input validation for explicit physical pools and model placement rules."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.config.validation import integer, number
from TokenSim.errors import ConfigurationError
import yaml
from .selectors import Rule, parse_rules

if TYPE_CHECKING:
    from TokenSim.config.protocol.domains import (
        DomainExpertParallelView,
        DomainParallelConfig,
    )
    from TokenSim.config.cluster_config import ClusterConfig
    from TokenSim.config.kv_transfer_config import KVTransferConfig
    from TokenSim.config.model_config import ModelSpec
    from .placement import Placement


def _unique(pairs):
    values = {}
    for key, value in pairs:
        if key in values:
            raise ConfigurationError(f"duplicate deployment field {key!r}")
        values[key] = value
    return values


class _Loader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        return _unique(self.construct_pairs(node, deep=deep))


def _fields(raw, context, *, allowed=None):
    if (
        not isinstance(raw, Mapping)
        or not raw
        or any(not isinstance(k, str) or not k.strip() for k in raw)
    ):
        raise ConfigurationError(
            f"{context} must be a nonempty mapping with named keys"
        )
    if allowed is not None:
        extra = set(raw) - allowed
        if extra:
            raise ConfigurationError(f"unknown {context} fields: {sorted(extra)}")
    return raw


@dataclass(frozen=True, slots=True)
class Hardware:
    device: str | tuple[str, ...]
    count: int
    topology: str | None = None
    network: str | None = None

    def __post_init__(self):
        integer(self.count, "hardware.count", minimum=1)
        if isinstance(self.device, (list, tuple)):
            if len(self.device) != self.count:
                raise ConfigurationError(
                    "hardware.device needs one identifier per device"
                )
            object.__setattr__(self, "device", tuple(self.device))
            devices = self.device
        else:
            devices = (self.device,)
        if any(not isinstance(v, str) or not v.strip() for v in devices):
            raise ConfigurationError("hardware.device requires nonempty identifiers")
        for name in ("topology", "network"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ConfigurationError(
                    f"hardware.{name} requires a nonempty identifier"
                )

    def device_at(self, index: int) -> str:
        if integer(index, "device index") >= self.count:
            raise ConfigurationError(f"device {index} outside hardware inventory")
        return self.device if isinstance(self.device, str) else self.device[index]


@dataclass(frozen=True, slots=True)
class Batching:
    """Limits applied after an input arrives at the operation's device pool."""

    wait_us: float = 0
    max_tokens: int | None = None
    max_inflight: int | None = None

    def __post_init__(self):
        number(self.wait_us, "batching.wait_us")
        for name in ("max_tokens", "max_inflight"):
            value = getattr(self, name)
            if value is not None:
                integer(value, f"batching.{name}", minimum=1)


@dataclass(frozen=True, slots=True)
class Pool:
    """Device identifiers are ordered with tensor ranks varying fastest."""

    name: str
    devices: tuple[int, ...]
    tp: int = 1
    pp: int = 1
    dp: int = 1
    ep: int = 1
    layer_counts: tuple[int, ...] | None = None
    expert_placement_strategy: str = "linear"
    expert_parallel: DomainExpertParallelView | None = None
    expert_ranks: tuple[int, ...] | None = None
    parallel: ParallelConfig | DomainParallelConfig | None = None
    simulation_overrides: Mapping[str, Any] = field(default_factory=dict)
    kv_transfer: KVTransferConfig | None = None
    batching: Batching | None = None

    def __post_init__(self):
        if self.batching is not None and not isinstance(self.batching, Batching):
            values = _fields(
                self.batching,
                "batching",
                allowed={"max_tokens", "wait_us", "max_inflight"},
            )
            object.__setattr__(self, "batching", Batching(**values))
        for axis in ("tp", "pp", "dp", "ep"):
            integer(getattr(self, axis), f"pool {self.name}.{axis}", minimum=1)
        if not isinstance(self.devices, (list, tuple)):
            raise ConfigurationError(f"pool {self.name} requires an array of devices")
        ids = tuple(integer(i, f"pool {self.name} device") for i in self.devices)
        if self.parallel is None:
            object.__setattr__(
                self,
                "parallel",
                ParallelConfig(
                    tensor_parallel_size=self.tp,
                    pipeline_parallel_size=self.pp,
                    data_parallel_size=self.dp,
                    enable_expert_parallel=self.ep > 1,
                    expert_parallel_size=self.ep if self.ep > 1 else None,
                    expert_placement_strategy=self.expert_placement_strategy,
                ),
            )
        object.__setattr__(
            self,
            "simulation_overrides",
            MappingProxyType(dict(self.simulation_overrides)),
        )
        if len(ids) != self.parallel.world_size or len(ids) != len(set(ids)):
            raise ConfigurationError(
                f"pool {self.name} needs TP * PP * DP distinct devices"
            )
        if self.expert_parallel is not None:
            if self.expert_ranks is None or len(self.expert_ranks) != len(ids):
                raise ConfigurationError(
                    f"pool {self.name} requires one expert rank per device"
                )
        object.__setattr__(self, "devices", ids)
        if self.layer_counts is not None:
            if (
                not isinstance(self.layer_counts, (list, tuple))
                or len(self.layer_counts) != self.pp
            ):
                raise ConfigurationError(
                    f"pool {self.name} needs one layer count per stage"
                )
            object.__setattr__(
                self,
                "layer_counts",
                tuple(
                    integer(v, f"pool {self.name} layer count", minimum=1)
                    for v in self.layer_counts
                ),
            )

    def stage_ranks(self, stage: int) -> tuple[int, ...]:
        return tuple(
            (dp * self.pp + stage) * self.tp + tp
            for dp in range(self.dp)
            for tp in range(self.tp)
        )


@dataclass(frozen=True, slots=True)
class Deployment:
    hardware: Hardware
    pools: Mapping[str, Pool]
    rules: tuple[Rule, ...]
    cluster: ClusterConfig | None = None

    def __post_init__(self):
        object.__setattr__(self, "pools", MappingProxyType(dict(self.pools)))
        object.__setattr__(self, "rules", tuple(self.rules))
        for name, pool in self.pools.items():
            if pool.name != name or max(pool.devices) >= self.hardware.count:
                raise ConfigurationError(f"invalid device mapping for pool {name!r}")
        for rule in self.rules:
            if rule.pool not in self.pools:
                raise ConfigurationError(
                    f"unknown pool {rule.pool!r} in {rule.selector}"
                )

    @classmethod
    def load(cls, path: str | Path) -> Deployment:
        path = Path(path).expanduser()
        try:
            text = path.read_text(encoding="utf-8")
            document = (
                json.loads(text, object_pairs_hook=_unique)
                if path.suffix.lower() == ".json"
                else yaml.load(text, Loader=_Loader)
            )
            return cls.from_mapping(document)
        except (
            OSError,
            ValueError,
            TypeError,
            yaml.YAMLError,
            ConfigurationError,
        ) as exc:
            raise ConfigurationError(f"invalid deployment {path}: {exc}") from exc

    @classmethod
    def from_mapping(cls, document: Mapping) -> Deployment:
        _fields(document, "deployment")
        if "worker_groups" in document or "num_workers" in document:
            from TokenSim.config.cluster_config import ClusterConfig

            try:
                return cls.from_cluster(ClusterConfig(**document))
            except (TypeError, ValueError) as exc:
                raise ConfigurationError(
                    f"invalid cluster configuration: {exc}"
                ) from exc
        _fields(document, "deployment", allowed={"hardware", "pools", "placement"})
        hardware = _fields(document.get("hardware"), "hardware")
        pools = _fields(document.get("pools"), "pools")
        try:
            inventory = Hardware(**hardware)
            definitions = {
                name: Pool(
                    name,
                    **_fields(
                        raw,
                        f"pool {name}",
                        allowed={
                            "devices",
                            "tp",
                            "pp",
                            "dp",
                            "ep",
                            "layer_counts",
                            "expert_placement_strategy",
                            "batching",
                        },
                    ),
                )
                for name, raw in pools.items()
            }
        except TypeError as exc:
            raise ConfigurationError(f"invalid deployment: {exc}") from exc
        return cls(
            inventory, definitions, parse_rules(document.get("placement"), definitions)
        )

    @classmethod
    def from_cluster(cls, cluster: ClusterConfig) -> Deployment:
        """Keep the original settings for transport, memory and protocol behavior."""
        from .cluster_input import normalize

        return normalize(cluster)

    def resolve(self, model: ModelSpec) -> Placement:
        from .placement import resolve

        return resolve(self, model)
