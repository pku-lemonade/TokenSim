"""Operator component costs and measurement provenance for ranked execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from TokenSim.latency.operator_table import OperatorEstimate, OperatorResolver
from TokenSim.latency.rank.queries import MATCH_TYPES

_MATCH_RANK = {name: rank for rank, name in enumerate(MATCH_TYPES)}


def _worst_match(match_types: Iterable[str]) -> str:
    """The least trustworthy match type of a composition (exact < ... < analytical)."""
    worst = "exact"
    for match_type in match_types:
        if _MATCH_RANK.get(match_type, len(MATCH_TYPES)) > _MATCH_RANK[worst]:
            worst = match_type if match_type in _MATCH_RANK else "analytical"
    return worst


def _compose_source_id(source_ids: Iterable[str]) -> str:
    unique = tuple(dict.fromkeys(source_ids))
    if not unique:
        return "composition:empty"
    if len(unique) == 1:
        return unique[0]
    return "compose:" + ":".join(unique)


def _compose_dataset_version(versions: Iterable[str]) -> str:
    unique = tuple(dict.fromkeys(v for v in versions if v))
    if not unique:
        return "unknown"
    if len(unique) == 1:
        return unique[0]
    return "compose:" + ":".join(unique)


def _estimate_dataset_version(
    resolver: OperatorResolver, estimate: OperatorEstimate
) -> str:
    """Label analytical estimates separately from a package row."""
    if estimate.match_type == "analytical":
        return f"analytical:{resolver.device.device_id}"
    return resolver.dataset_version or f"unknown:{resolver.device.device_id}"


@dataclass(frozen=True)
class OperatorComponent:
    """One operator of an AF stage and how it was priced."""

    name: str
    table: str
    key: Mapping[str, Any]
    latency_us: float
    match_type: str
    source_id: str
    dataset_version: str = ""
    covered_operations: tuple[str, ...] = ()
    work: Mapping[str, float] | None = None
    analytical_bounds: Mapping[str, float] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "table": self.table,
            "key": dict(self.key),
            "latency_us": self.latency_us,
            "match_type": self.match_type,
            "source_id": self.source_id,
            "dataset_version": self.dataset_version,
            "covered_operations": self.covered_operations,
            **(
                {"work_flops_by_dtype": dict(self.work)}
                if self.work is not None
                else {}
            ),
            **(
                {"analytical_bounds": dict(self.analytical_bounds)}
                if self.analytical_bounds is not None
                else {}
            ),
        }
