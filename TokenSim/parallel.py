from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Sequence

from TokenSim.comm.collective_types import (
    CollectiveEstimate,
    CollectiveQuery,
    EPAllToAllQuery,
)
from TokenSim.comm.collectives import CollectiveModel
from TokenSim.config.parallel_config import ParallelConfig, ParallelRankInfo
from TokenSim.errors import ConfigurationError
from TokenSim.hardware.topology import TopologyPlacement


@dataclass
class ParallelSyncEvent:
    kind: str
    source_worker_id: int
    target_worker_id: int | None
    dp_rank: int
    tp_rank: int
    pp_rank: int
    bytes: int
    latency: float
    link_type: str
    group_size: int = 1
    match_type: str = "analytical"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "source_worker_id": self.source_worker_id,
            "target_worker_id": self.target_worker_id,
            "dp_rank": self.dp_rank,
            "tp_rank": self.tp_rank,
            "pp_rank": self.pp_rank,
            "bytes": self.bytes,
            "latency": self.latency,
            "link_type": self.link_type,
            "group_size": self.group_size,
            "match_type": self.match_type,
        }


@dataclass
class ParallelStats:
    latency_total: float = 0.0
    tp_collective_latency: float = 0.0
    pp_transfer_latency: float = 0.0
    ep_all2all_latency: float = 0.0
    sync_event_count: int = 0
    tp_shard_event_count: int = 0
    # Aggregated in place of a per-event list: one entry per step used to grow
    # RSS unboundedly while the export only needs totals.
    link_type_counts: dict[str, int] = field(default_factory=dict)
    match_type_counts: dict[str, int] = field(default_factory=dict)

    def record_event(self, event: ParallelSyncEvent) -> None:
        self.sync_event_count += 1
        self.latency_total += event.latency
        self.link_type_counts[event.link_type] = (
            self.link_type_counts.get(event.link_type, 0) + 1
        )
        self.match_type_counts[event.match_type] = (
            self.match_type_counts.get(event.match_type, 0) + 1
        )
        if event.kind in {"tp_collective", "tp_embedding", "tp_logits"}:
            self.tp_collective_latency += event.latency
        elif event.kind == "pp_stage_transfer":
            self.pp_transfer_latency += event.latency
        elif event.kind == "ep_all2all":
            self.ep_all2all_latency += event.latency

    def record_tp_shard(self) -> None:
        self.tp_shard_event_count += 1

    def aggregate(self, other: "ParallelStats") -> "ParallelStats":
        link_type_counts = dict(self.link_type_counts)
        for link_type, count in other.link_type_counts.items():
            link_type_counts[link_type] = link_type_counts.get(link_type, 0) + count
        match_type_counts = dict(self.match_type_counts)
        for match_type, count in other.match_type_counts.items():
            match_type_counts[match_type] = match_type_counts.get(match_type, 0) + count
        return ParallelStats(
            latency_total=self.latency_total + other.latency_total,
            tp_collective_latency=self.tp_collective_latency
            + other.tp_collective_latency,
            pp_transfer_latency=self.pp_transfer_latency + other.pp_transfer_latency,
            ep_all2all_latency=self.ep_all2all_latency + other.ep_all2all_latency,
            sync_event_count=self.sync_event_count + other.sync_event_count,
            tp_shard_event_count=self.tp_shard_event_count + other.tp_shard_event_count,
            link_type_counts=link_type_counts,
            match_type_counts=match_type_counts,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "parallel_latency_total": self.latency_total,
            "parallel_tp_collective_latency": self.tp_collective_latency,
            "parallel_pp_transfer_latency": self.pp_transfer_latency,
            "parallel_ep_all2all_latency": self.ep_all2all_latency,
            "parallel_sync_event_count": self.sync_event_count,
            "parallel_tp_shard_event_count": self.tp_shard_event_count,
            "parallel_link_type_counts": dict(self.link_type_counts),
            "parallel_comm_match_type_counts": dict(self.match_type_counts),
        }


@dataclass(frozen=True, slots=True)
class RankGroups:
    tensor: tuple[int, ...]
    expert: tuple[int, ...]
    next_stage: int | None


def parallel_groups(workers, parallel, layout=None):
    """Resolve participants once from assigned ranks, excluding unbound devices."""
    tensors, experts, stages = defaultdict(list), defaultdict(list), {}
    ranks = {}
    for index, worker in enumerate(workers):
        worker_id = getattr(worker, "id", index)
        rank = getattr(worker, "rank_info", worker)
        if rank is None:
            continue
        config = getattr(worker, "parallel_config", None) or parallel
        domain = getattr(worker, "execution_domain", None)
        if layout is not None:
            bindings = layout.bindings_for_physical(worker.physical_worker_ref.identity)
            if bindings:
                rank = next((b for b in bindings if b.is_scheduler_leader), bindings[0])
                domain = rank.domain
                config = layout.domain_runtime(domain).parallel_config()
        dp, pp, tp = rank.dp_rank, rank.pp_rank, rank.tp_rank
        tensor = (domain, pp, dp)
        expert = (domain, pp, config.expert_parallel_group(dp, tp))
        tensors[tensor].append(worker_id)
        experts[expert].append(worker_id)
        stages[domain, pp, dp, tp] = worker_id
        ranks[worker_id] = (config, tensor, expert, (domain, pp + 1, dp, tp))
    tensors = {key: tuple(ids) for key, ids in tensors.items()}
    experts = {key: tuple(ids) for key, ids in experts.items()}
    return {
        worker_id: RankGroups(
            tensors[tensor] if config.tensor_parallel_size > 1 else (worker_id,),
            experts[expert],
            stages.get(successor),
        )
        for worker_id, (config, tensor, expert, successor) in ranks.items()
    }


class ParallelCommunicator:
    """Estimate collective and point-to-point costs for a compiled rank group."""

    def __init__(
        self,
        *,
        placement: TopologyPlacement,
        collective_model: CollectiveModel,
        workers: Sequence[Any] | None = None,
        groups: RankGroups | None = None,
        worker_id: int,
        rank_info: ParallelRankInfo,
        parallel_config: ParallelConfig,
        dtype: str = "fp16",
    ) -> None:
        self.placement = placement
        self.collective_model = collective_model
        if groups is None:
            groups = parallel_groups(workers or (), parallel_config).get(worker_id)
        self.groups = groups or RankGroups((worker_id,), (worker_id,), None)
        self.worker_id = worker_id
        self.rank_info = rank_info
        self.parallel_config = parallel_config
        self.dtype = dtype
        self.stats = ParallelStats()
        self.collective_observer = None

    def tp_group(self) -> tuple[int, ...]:
        return self.groups.tensor

    def ep_group(self) -> tuple[int, ...]:
        return self.groups.expert

    def pp_next_worker(self) -> int | None:
        return self.groups.next_stage

    def _link_type(self, worker_ids: Sequence[int]) -> str:
        return self.placement.level_name(self.placement.lowest_common_level(worker_ids))

    # -- estimates ------------------------------------------------------------

    def estimate_tp_collective(
        self,
        bytes_: int,
        operation: str = "all_reduce",
        count: int = 1,
        *,
        scope: str = "tp_collective",
    ) -> float:
        """Latency (seconds) of ``count`` identical collectives over the TP group."""
        if scope not in {"tp_collective", "tp_embedding", "tp_logits"}:
            raise ConfigurationError(
                f"unsupported tensor-parallel collective scope {scope!r}"
            )
        if self.parallel_config.tensor_parallel_size <= 1 or bytes_ <= 0 or count <= 0:
            return 0.0
        group = self.tp_group()
        if len(group) <= 1:
            return 0.0
        estimate = self._collective(operation, bytes_, group)
        latency = (
            estimate.latency_s
            * count
            * self.parallel_config.tensor_parallel_collective_latency_scale
        )
        self._record(scope, None, bytes_ * count, latency, group, estimate)
        return latency

    def estimate_pp_stage_transfer(self, bytes_: int, count: int = 1) -> float:
        if (
            self.parallel_config.pipeline_parallel_size <= 1
            or bytes_ <= 0
            or count <= 0
        ):
            return 0.0
        target = self.pp_next_worker()
        if target is None or target == self.worker_id:
            return 0.0
        estimate = self.collective_model.point_to_point(
            bytes_, self.placement.layout([self.worker_id, target])
        )
        latency = (
            estimate.latency_s
            * count
            * self.parallel_config.pipeline_parallel_activation_latency_scale
        )
        self._record(
            "pp_stage_transfer",
            target,
            bytes_ * count,
            latency,
            (self.worker_id, target),
            estimate,
        )
        return latency

    def estimate_ep_all2all(
        self,
        bytes_: int,
        count: int = 1,
        *,
        num_tokens: int | None = None,
        hidden_size: int | None = None,
        top_k: int = 1,
        num_experts: int = 1,
        activation_bytes: float = 2.0,
    ) -> float:
        """Latency (seconds) of ``count`` MoE layers' dispatch+combine over the EP group.

        With the MoE shape supplied, measured DeepEP tables are consulted through
        :meth:`CollectiveModel.ep_all2all`; ``bytes_`` alone prices one plain
        all-to-all per call (legacy behaviour, ``count`` calls).
        """
        if count <= 0:
            return 0.0
        group = self.ep_group()
        if len(group) <= 1:
            return 0.0
        layout = self.placement.layout(group)
        if num_tokens is not None and hidden_size is not None:
            if num_tokens <= 0:
                return 0.0
            estimate = self.collective_model.ep_all2all(
                EPAllToAllQuery(
                    layout=layout,
                    num_tokens=int(num_tokens),
                    hidden_size=int(hidden_size),
                    top_k=int(top_k),
                    num_experts=int(num_experts),
                    dtype=self.dtype,
                    mode=self.parallel_config.all2all_backend,
                    activation_bytes=activation_bytes,
                )
            )
            payload = int(estimate.message_bytes * 2)
        else:
            if bytes_ <= 0:
                return 0.0
            estimate = self._collective("all_to_all", bytes_, group)
            payload = int(bytes_)
        latency = estimate.latency_s * count
        self._record("ep_all2all", None, payload * count, latency, group, estimate)
        return latency

    def estimate_point_to_point(self, bytes_: int, target_worker_id: int) -> float:
        """One-off transfer (KV cache migration) to another worker, in seconds."""
        if bytes_ <= 0 or target_worker_id == self.worker_id:
            return 0.0
        estimate = self.collective_model.point_to_point(
            bytes_, self.placement.layout([self.worker_id, target_worker_id])
        )
        return estimate.latency_s

    def record_tp_shard(self) -> None:
        self.stats.record_tp_shard()

    def describe(self) -> dict[str, Any]:
        """Groups this rank communicates in and the topology level each spans."""
        tp = self.tp_group()
        ep = self.ep_group()
        return {
            "topology": self.placement.topology.topology_id,
            "device_index": self.placement.device_index(self.worker_id),
            "tp_group": list(tp),
            "tp_group_fan": list(self.placement.layout(tp).fan) if tp else [],
            "tp_group_link": self._link_type(tp) if tp else "local",
            "ep_group": list(ep),
            "ep_group_size": len(ep),
            "ep_group_fan": list(self.placement.layout(ep).fan) if ep else [],
            "ep_group_link": self._link_type(ep) if ep else "local",
            "ep_group_count": self.parallel_config.expert_parallel_group_count,
        }

    # -- internals ---------------------------------------------------------------

    def _collective(
        self, operation: str, bytes_: int, group: Sequence[int]
    ) -> CollectiveEstimate:
        layout = self.placement.layout(group)
        return self.collective_model.estimate(
            CollectiveQuery(
                operation=operation,
                message_bytes=float(bytes_),
                layout=layout,
                dtype=self.dtype,
            )
        )

    def _record(
        self,
        kind: str,
        target: int | None,
        bytes_: int,
        latency: float,
        group: Sequence[int],
        estimate: CollectiveEstimate,
    ) -> None:
        if self.collective_observer is not None:
            self.collective_observer(kind, bytes_, latency, group, estimate)
        self.stats.record_event(
            ParallelSyncEvent(
                kind=kind,
                source_worker_id=self.worker_id,
                target_worker_id=target,
                dp_rank=self.rank_info.dp_rank,
                tp_rank=self.rank_info.tp_rank,
                pp_rank=self.rank_info.pp_rank,
                bytes=int(bytes_),
                latency=latency,
                link_type=self._link_type(group),
                group_size=len(group),
                match_type=estimate.match_type,
            )
        )
