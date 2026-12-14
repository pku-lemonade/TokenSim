"""Worker groups, shared cluster construction and rank assignment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import ConfigDict, field_validator
from pydantic.dataclasses import Field, dataclass

from TokenSim.config.protocol.domains import (
    DomainRankMapping,
    ExecutionDomainConfig,
    PhysicalWorkerRef,
)
from TokenSim.config.protocol.settings import AFConfig
from TokenSim.config.protocol.topology import ClusterTopologyMixin
from TokenSim.config.protocol.validation import ClusterDomainValidationMixin
from TokenSim.config.constants import (
    LEGACY_ROLE_CAPABILITIES,
    WORKER_CAPABILITIES,
    WORKER_CAPABILITY_ORDER,
    WORKER_ROLES,
    WORKER_ROLE_PREFIXES,
)
from TokenSim.config.kv_transfer_config import KVTransferConfig
from TokenSim.config.parallel_config import ParallelConfig, ParallelRankInfo
from TokenSim.config.validation import integer
from TokenSim.errors import ConfigurationError


@dataclass(config=ConfigDict(extra="forbid"))
class WorkerConfig:
    role: str | None
    hardware: str
    network: str
    nettype: str
    name: str | None = None
    capabilities: tuple[str, ...] = ()
    rank_info: ParallelRankInfo | None = None
    physical_worker_ref: "PhysicalWorkerRef | None" = None
    # Explicit topology device index (optional) and the operator-data backend
    # (e.g. vllm, trtllm, analytical) whose tables price this worker's kernels.
    device_index: int | None = None
    operator_backend: str | None = None
    parallel_config: ParallelConfig | None = None
    execution_domain: str | None = None
    kv_transfer: KVTransferConfig | None = None
    simulation_overrides: dict[str, Any] = Field(default_factory=dict)


@dataclass(config=ConfigDict(extra="forbid"))
class WorkerGroupConfig:
    role: str | None = None
    hardware: str | list[str] = ""
    num_workers: int = 0
    network: str = "net1"
    name: str | None = None
    capabilities: tuple[str, ...] = ()
    # Explicit topology device indices for the group's workers (optional).
    device_indices: list[int] | None = None
    # Which operator-data backend (e.g. trtllm, vllm, analytical) to use.
    operator_backend: str | None = None
    parallel_config: ParallelConfig | None = None
    kv_transfer: KVTransferConfig | None = None
    simulation_overrides: dict[str, Any] = Field(default_factory=dict)

    @field_validator("hardware", mode="before")
    @classmethod
    def _validate_hardware_type(cls, value: Any) -> str | list[str]:
        identifiers = value if isinstance(value, list) else [value]
        if not identifiers or any(
            not isinstance(item, str) or not item.strip() for item in identifiers
        ):
            raise ConfigurationError(
                "worker group hardware requires a non-empty device id or a list of device ids"
            )
        return value

    @field_validator("num_workers", mode="before")
    @classmethod
    def _validate_num_workers_type(cls, value: Any) -> int:
        if type(value) is not int:
            raise ConfigurationError(
                "worker group num_workers must be a positive integer"
            )
        return value

    def __post_init__(self) -> None:
        context = f"worker group {self.name!r}" if self.name else "worker group"
        if self.role is not None and self.role not in WORKER_ROLES:
            raise ConfigurationError(
                f"{context} has unsupported role {self.role!r}; expected one of "
                + f"{sorted(WORKER_ROLES)}"
            )
        if self.num_workers < 1:
            raise ConfigurationError(
                f"{context} num_workers must be a positive integer"
            )
        if isinstance(self.hardware, str) and not self.hardware.strip():
            raise ConfigurationError(f"{context} hardware must be a non-empty string")
        if isinstance(self.hardware, list) and len(self.hardware) != self.num_workers:
            raise ConfigurationError(
                f"{context} hardware list must have num_workers entries"
            )
        if not isinstance(self.network, str) or not self.network.strip():
            raise ConfigurationError(f"{context} network must be a non-empty string")
        if (
            self.device_indices is not None
            and len(self.device_indices) != self.num_workers
        ):
            raise ConfigurationError(
                f"{context} device_indices must have num_workers entries"
            )
        if self.operator_backend is not None and (
            not isinstance(self.operator_backend, str)
            or not self.operator_backend.strip()
        ):
            raise ConfigurationError(
                f"{context} operator_backend must be a non-empty string"
            )

        for index in self.device_indices or ():
            integer(index, "device_index")

        declared = tuple(self.capabilities)
        if len(declared) != len(set(declared)):
            raise ConfigurationError(
                f"{context} capabilities contains duplicate values"
            )
        unknown = set(declared) - WORKER_CAPABILITIES
        if unknown:
            raise ConfigurationError(
                f"{context} has unsupported capabilities {sorted(unknown)}; expected values "
                + f"from {sorted(WORKER_CAPABILITIES)}"
            )

        inferred = LEGACY_ROLE_CAPABILITIES.get(self.role, frozenset())
        if not declared:
            if self.role is None:
                raise ConfigurationError(
                    f"{context} must declare a legacy role or non-empty capabilities"
                )
            declared = tuple(inferred)
        elif self.role is not None:
            declared_complete = set(declared) & {"prefill", "decode_full"}
            if declared_complete != set(inferred):
                raise ConfigurationError(
                    f"{context} role {self.role!r} conflicts with capabilities "
                    + f"{sorted(declared_complete)}"
                )
        self.capabilities = tuple(
            capability
            for capability in WORKER_CAPABILITY_ORDER
            if capability in declared
        )

    def workers(self, networks):
        return [
            WorkerConfig(
                role=self.role,
                hardware=(
                    self.hardware[worker_index]
                    if isinstance(self.hardware, list)
                    else self.hardware
                ),
                network=self.network,
                nettype=networks[self.network],
                name=self.name,
                capabilities=self.capabilities,
                physical_worker_ref=PhysicalWorkerRef(
                    group_name=self.name or f"unbound:{self.role or 'af'}",
                    worker_index=worker_index,
                ),
                device_index=(
                    self.device_indices[worker_index]
                    if self.device_indices is not None
                    else None
                ),
                operator_backend=self.operator_backend,
                parallel_config=self.parallel_config,
                execution_domain=(
                    self.name if self.parallel_config is not None else None
                ),
                kv_transfer=self.kv_transfer,
                simulation_overrides=self.simulation_overrides,
            )
            for worker_index in range(self.num_workers)
        ]

    def __str__(self):
        if self.role is None:
            return f"{self.name or 'af'}{self.num_workers:g}"
        return f"{WORKER_ROLE_PREFIXES[self.role]}{self.num_workers:g}"


@dataclass(config=ConfigDict(extra="forbid"))
class ClusterConfig(ClusterTopologyMixin, ClusterDomainValidationMixin):
    num_workers: int
    networks: dict[str, str]
    worker_groups: list[WorkerGroupConfig] = Field(default_factory=list)
    kv_transfer: KVTransferConfig | None = None
    parallel_config: ParallelConfig | None = None
    # Optional explicit KV capacity.  A total capacity is divided across
    # data-parallel replicas; a per-rank value takes precedence only when the
    # total is omitted.
    kv_cache_capacity_tokens_total: int | None = None
    kv_cache_capacity_tokens_per_dp_rank: int | None = None
    # Optional catalog topology id (data/topologies/*.yaml). When omitted a
    # two-level topology is synthesized from ``networks``.
    topology: str | None = None
    af: AFConfig = Field(default_factory=AFConfig)

    @field_validator("num_workers", mode="before")
    @classmethod
    def _validate_num_workers_type(cls, value: Any) -> int:
        if type(value) is not int or value < 0:
            raise ConfigurationError(
                "cluster num_workers must be a non-negative integer"
            )
        return value

    def __post_init__(self) -> None:
        self._normalize_group_names()
        self._validate_groups()
        self.af.validate_dtype_style()
        if self.af.enabled:
            self._normalize_execution_domains()
            self._normalize_communication_fabrics()
            self._validate_af_topology()
            self._validate_execution_domains()
        self._validate_cache_capacity()

    def _normalize_group_names(self) -> None:
        role_indexes: dict[str, int] = {}
        for group in self.worker_groups:
            if group.name is None:
                role_name = group.role or "af"
                index = role_indexes.get(role_name, 0)
                group.name = f"legacy-{role_name}-{index}"
                role_indexes[role_name] = index + 1

    def _validate_groups(self) -> None:
        names: set[str] = set()
        for group in self.worker_groups:
            if not isinstance(group.name, str) or not group.name.strip():
                raise ConfigurationError("worker group name must be a non-empty string")
            if group.name in names:
                raise ConfigurationError(f"duplicate worker group name {group.name!r}")
            names.add(group.name)
            if group.network not in self.networks:
                raise ConfigurationError(
                    f"worker group {group.name!r} references unknown network "
                    + f"{group.network!r}"
                )

    def _validate_cache_capacity(self) -> None:
        integer(self.num_workers, "cluster num_workers")
        if sum(group.num_workers for group in self.worker_groups) != self.num_workers:
            raise ConfigurationError(
                "cluster num_workers must equal the worker group total"
            )
        for field_name in (
            "kv_cache_capacity_tokens_total",
            "kv_cache_capacity_tokens_per_dp_rank",
        ):
            value = getattr(self, field_name)
            if value is not None and value <= 0:
                raise ConfigurationError(f"{field_name} must be positive when provided")
        if (
            self.kv_cache_capacity_tokens_total is not None
            and self.kv_cache_capacity_tokens_per_dp_rank is not None
        ):
            raise ConfigurationError(
                "kv_cache_capacity_tokens_total and "
                "kv_cache_capacity_tokens_per_dp_rank are mutually exclusive"
            )

    @classmethod
    def from_file(cls, filename):
        try:
            return cls(**json.loads(Path(filename).read_text()))
        except (OSError, ValueError, TypeError) as error:
            raise ConfigurationError(
                f"invalid cluster configuration {filename}: {error}"
            ) from error

    def effective_kv_transfer(
        self,
        override: KVTransferConfig | None = None,
    ) -> KVTransferConfig:
        return override or self.kv_transfer or KVTransferConfig.default()

    def effective_parallel_config(
        self,
        override: ParallelConfig | None = None,
    ) -> ParallelConfig:
        return override or self.parallel_config or ParallelConfig.default()

    def effective_kv_cache_capacity_per_dp_rank(
        self,
        parallel_config: ParallelConfig,
    ) -> int | None:
        if self.kv_cache_capacity_tokens_per_dp_rank is not None:
            return self.kv_cache_capacity_tokens_per_dp_rank
        if self.kv_cache_capacity_tokens_total is None:
            return None
        capacity = (
            self.kv_cache_capacity_tokens_total // parallel_config.data_parallel_size
        )
        if capacity == 0:
            raise ConfigurationError(
                "total KV capacity must provide tokens to every DP rank"
            )
        return capacity

    def workers(self, parallel_config: ParallelConfig | None = None):
        workers = [
            worker
            for worker_group in self.worker_groups
            for worker in worker_group.workers(self.networks)
        ]
        effective_config = (
            parallel_config or self.parallel_config or ParallelConfig.default()
        )
        if any(w.parallel_config is not None for w in workers):
            from TokenSim.config.serving_domains import assign_domain_ranks

            return assign_domain_ranks(self, workers, effective_config)
        if not self.af.enabled:
            owners = [w for w in workers if w.capabilities != ("compute",)]
            validate_worker_count(len(owners), effective_config)
            for global_rank, worker in enumerate(owners):
                worker.rank_info = ParallelRankInfo.from_global_rank(
                    global_rank,
                    effective_config,
                )
            return workers

        mappings: dict[str, tuple[ExecutionDomainConfig, DomainRankMapping]] = {}
        for domain in sorted(self.af.execution_domains, key=lambda item: item.name):
            for instance in sorted(
                domain.logical_instances, key=lambda item: item.name
            ):
                for mapping in instance.rank_mapping:
                    mappings.setdefault(
                        mapping.physical_worker.identity,
                        (domain, mapping),
                    )
        unbound = [
            worker
            for worker in workers
            if worker.physical_worker_ref.identity not in mappings
        ]
        if unbound:
            validate_worker_count(len(unbound), effective_config)
        unbound_ranks = {
            worker.physical_worker_ref.identity: index
            for index, worker in enumerate(unbound)
        }
        for worker in workers:
            resolved = mappings.get(worker.physical_worker_ref.identity)
            if resolved is None:
                worker.rank_info = ParallelRankInfo.from_global_rank(
                    unbound_ranks[worker.physical_worker_ref.identity], effective_config
                )
                continue
            domain, mapping = resolved
            worker.rank_info = ParallelRankInfo(
                global_rank=mapping.domain_rank,
                rank_in_dp_group=(
                    mapping.pp_rank * domain.parallel.tensor_parallel_size
                    + mapping.tp_rank
                ),
                tp_rank=mapping.tp_rank,
                pp_rank=mapping.pp_rank,
                dp_rank=mapping.dp_rank,
                kv_cache_group_id=f"dp{mapping.dp_rank}-pp{mapping.pp_rank}",
            )
        return workers

    def __str__(self):
        return "".join(str(worker_group) for worker_group in self.worker_groups)


def validate_worker_count(num_workers: int, parallel_config: ParallelConfig) -> None:
    if parallel_config.world_size == 1:
        return
    if num_workers != parallel_config.world_size:
        raise ConfigurationError(
            "worker count must equal tensor_parallel_size * pipeline_parallel_size "
            + "* data_parallel_size for explicit parallel topologies; "
            + f"got num_workers={num_workers}, expected={parallel_config.world_size}"
        )
