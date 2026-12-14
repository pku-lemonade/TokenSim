"""Input validation for explicit physical pools and model placement rules."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import yaml

from TokenSim.config.cluster_config import ClusterConfig
from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.config.validation import integer, number
from TokenSim.errors import ConfigurationError

from .placement import resolve
from .selectors import Rule, parse_rules

if TYPE_CHECKING:
    from TokenSim.config.kv_transfer_config import KVTransferConfig
    from TokenSim.config.model_config import ModelSpec
    from TokenSim.config.protocol.domains import (
        DomainExpertParallelView,
        DomainParallelConfig,
    )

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
        """Preserve cluster settings and keep worker IDs distinct from topology slots."""
        workers = cluster.workers()
        if not workers:
            raise ConfigurationError("a deployment requires at least one worker")
        device_types = tuple(w.hardware for w in workers)
        networks = {w.nettype for w in workers}
        hardware = Hardware(
            device=device_types[0] if len(set(device_types)) == 1 else device_types,
            count=len(workers),
            topology=cluster.topology,
            network=next(iter(networks)) if len(networks) == 1 else None,
        )
        pools, rules = {}, []
        complete = {}
        for phase, capability in (("prefill", "prefill"), ("decode", "decode_full")):
            if phase == "decode" and cluster.af.enabled:
                continue
            groups = {}
            for index, worker in enumerate(workers):
                if capability in worker.capabilities:
                    groups.setdefault(worker.execution_domain or phase, []).append(
                        index
                    )
            names = []
            for name, group in groups.items():
                indices = tuple(group)
                if indices not in complete:
                    complete[indices] = _complete_pool(cluster, workers, name, indices)
                pool = complete[indices]
                pools[pool.name] = pool
                names.append(pool.name)
            if names:
                rules.append(Rule(names[0], phase, alternatives=tuple(names[1:])))
        if cluster.af.enabled:
            devices = {w.physical_worker_ref.identity: i for i, w in enumerate(workers)}
            attention, ffn = cluster.af_domains
            for domain in (attention, ffn):
                if domain.name in pools:
                    raise ConfigurationError(f"duplicate pool {domain.name!r}")
                pools[domain.name] = _domain_pool(domain, devices)
            rules.append(Rule(attention.name, "decode"))
            rules.append(Rule(ffn.name, "decode", "ffn"))
        return cls(hardware, pools, tuple(rules), cluster)

    def resolve(self, model: ModelSpec) -> Placement:
        return resolve(self, model)


def _complete_pool(cluster, workers, name, indices):
    selected = [workers[i] for i in indices]
    worker = selected[0]
    layout = worker.parallel_config or cluster.effective_parallel_config()
    if any(
        (w.parallel_config or cluster.effective_parallel_config()) != layout
        for w in selected
    ):
        raise ConfigurationError(f"{name} has incompatible parallel layouts")
    return Pool(
        name,
        tuple(indices),
        tp=layout.tensor_parallel_size,
        pp=layout.pipeline_parallel_size,
        dp=layout.data_parallel_size if layout.world_size > 1 else len(indices),
        ep=layout.expert_parallel_group_size,
        parallel=layout if layout.world_size == len(indices) else None,
        simulation_overrides=worker.simulation_overrides,
        kv_transfer=worker.kv_transfer,
        expert_placement_strategy=layout.expert_placement_strategy,
    )


def _domain_pool(domain, devices):
    layout = domain.parallel
    mappings = sorted(
        (
            mapping
            for instance in domain.logical_instances
            for mapping in instance.rank_mapping
        ),
        key=lambda item: item.domain_rank,
    )
    return Pool(
        name=domain.name,
        devices=tuple(devices[item.physical_worker.identity] for item in mappings),
        tp=layout.tensor_parallel_size,
        pp=layout.pipeline_parallel_size,
        dp=layout.data_parallel_size,
        ep=layout.expert_parallel_size,
        layer_counts=layout.pipeline_layer_counts,
        parallel=layout,
        expert_parallel=domain.expert_parallel,
        expert_ranks=tuple(item.ep_rank for item in mappings),
        expert_placement_strategy=layout.expert_placement_strategy,
    )
