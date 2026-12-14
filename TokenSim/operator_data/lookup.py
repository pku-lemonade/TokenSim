from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from TokenSim.config.validation import boolean, number
from TokenSim.errors import ConfigurationError
from TokenSim.operator_data.package import OperatorDataPackage
from TokenSim.operator_data.schema import (
    TABLE_SPECS,
    AxisSpec,
    TableSpec,
)

MATCH_TYPES = ("exact", "interpolated", "extrapolated")
EXTRAPOLATION_MODES = ("none", "hold", "scale", "analytical", "empirical")
# How a consumer of the tables (operator backend, collective model) treats a
# query that no measured row answers: fall back to the analytical model and
# report the miss, raise, or never consult tables at all.
FALLBACK_POLICIES = ("table_first", "table_only", "analytical_only")
# Why a lookup failed; the missing-shape report groups by these.
MISSING_KINDS = (
    "table_absent",  # the package ships no rows for this table
    "discrete_key",  # rows exist, none for this dtype/heads/... combination
    "out_of_range",  # an axis value lies beyond the extrapolation bound
    "extrapolation_disabled",
    "interpolation_disabled",
    "no_measured_mode",  # the configured algorithm/mode is analytical by design
    "malformed_key",
    "unknown_table",
)

# Returns the analytical (model-based) latency in microseconds for a fully
# specified key, or ``None`` when the model cannot price that key.
AnalyticalScaler = Callable[[str, Mapping[str, Any]], "float | None"]


class MissingOperatorDataError(LookupError):
    def __init__(
        self,
        table_name: str,
        key: Mapping[str, Any],
        reason: str,
        kind: str = "discrete_key",
    ) -> None:
        if kind not in MISSING_KINDS:
            raise ValueError(f"unknown missing-data kind {kind!r}")
        self.table_name = table_name
        self.key = dict(key)
        self.reason = reason
        self.kind = kind
        super().__init__(f"{table_name} lookup failed for key={self.key}: {reason}")


def normalize_query_key(table: str, key: Mapping[str, Any]) -> dict[str, Any]:
    if table not in TABLE_SPECS:
        raise MissingOperatorDataError(
            table, key, "unknown table", kind="unknown_table"
        )
    spec = TABLE_SPECS[table]
    try:
        return spec.normalize_key(key)
    except ValueError as exc:
        raise MissingOperatorDataError(
            spec.name, key, str(exc), kind="malformed_key"
        ) from exc


@dataclass(frozen=True)
class LookupResult:
    latency_us: float
    match_type: str
    source_id: str
    key: Mapping[str, Any]
    table: str
    detail: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LookupPolicy:
    """Controls how far a query may stray from measured points.

    ``interpolate``: allow interpolation along the table's declared axes when
    all discrete keys match.

    ``extrapolate``: what to do when a query lies outside the measured range on
    an axis (the boundary row is always the starting point):

    * ``analytical``: keep the boundary row's measured efficiency and
      let the analytical model carry the growth, i.e.
      ``latency = measured(boundary) * analytical(target) / analytical(boundary)``.
      This is the strategy AIConfigurator uses past its collected range. It
      needs an :data:`AnalyticalScaler`; without one it behaves like ``scale``.
    * ``empirical``: fit a power-law exponent from the measured data along
      the extrapolated axis, then scale as ``(target / boundary) ** alpha``.
      Captures sub-linear kernel scaling (e.g. FlashAttention) that the
      roofline model overestimates. Falls back to ``analytical`` when fewer
      than 3 measured points are available for fitting.
    * ``scale``: multiply the boundary latency by ``target / boundary`` on
      logarithmic axes when the target is larger (work grows with the axis).
    * ``hold``: return the boundary latency unchanged.
    * ``none``: raise :class:`MissingOperatorDataError`.

    ``max_extrapolation_ratio`` bounds how far past the boundary a query may go
    in either direction before it is treated as missing.
    """

    interpolate: bool = True
    extrapolate: str = "analytical"
    max_extrapolation_ratio: float = 16.0
    interpolation_space: str = "axis"

    def __post_init__(self) -> None:
        boolean(self.interpolate, "interpolate")
        number(self.max_extrapolation_ratio, "max_extrapolation_ratio", minimum=1)
        if self.extrapolate not in EXTRAPOLATION_MODES:
            raise ConfigurationError(
                f"extrapolate must be one of {EXTRAPOLATION_MODES}"
            )
        if self.interpolation_space not in ("axis", "analytical"):
            raise ConfigurationError("interpolation_space must be axis or analytical")


class OperatorLookup:
    """Exact-first lookup with controlled multi-axis interpolation.

    Rows are indexed by their discrete key; within one discrete key the axis
    values form a (possibly ragged) grid. Interpolation walks the axes in the
    order declared by the :class:`TableSpec`, blending in log or linear space
    per axis, so a GEMM query resolves ``k`` then ``n`` then ``m``.
    """

    def __init__(
        self,
        package: OperatorDataPackage,
        policy: LookupPolicy | None = None,
        analytical_scaler: AnalyticalScaler | None = None,
        *,
        bind_analytical_axes: bool = True,
    ) -> None:
        self.package = package
        self.policy = policy or LookupPolicy()
        self.analytical_scaler = analytical_scaler
        # Nonseparable growth models (fixed weights + variable KV reads)
        # must evaluate inner-axis growth at the selected outer-axis node.
        # False retains the legacy coordinate behavior for explicit replay.
        boolean(bind_analytical_axes, "bind_analytical_axes")
        self.bind_analytical_axes = bind_analytical_axes
        # The index is owned by the (immutable) package and shared by every
        # lookup created for it; see OperatorDataPackage.lookup_index.
        index = package.lookup_index
        self._exact: Mapping[str, Mapping[tuple[Any, ...], Mapping[str, Any]]] = {
            name: table.exact for name, table in index.items()
        }
        self._grids: Mapping[str, Mapping[tuple[Any, ...], Any]] = {
            name: table.grids for name, table in index.items()
        }

    # -- public API --------------------------------------------------------

    @property
    def semantics(self) -> str:
        return "bound_axes_v1" if self.bind_analytical_axes else "target_axes_legacy"

    def has_table(self, table_name: str) -> bool:
        return bool(self._exact.get(table_name))

    def row_count(self, table_name: str) -> int:
        return len(self._exact.get(table_name, {}))

    def lookup(
        self,
        table_name: str,
        key: Mapping[str, Any],
        scaler: AnalyticalScaler | None = None,
    ) -> LookupResult:
        """Resolve ``key``; ``scaler`` overrides the instance-level analytical scaler."""
        normalized = normalize_query_key(table_name, key)
        spec = TABLE_SPECS[table_name]
        exact = self._exact.get(table_name)
        if not exact:
            raise MissingOperatorDataError(
                table_name,
                normalized,
                "table has no rows in this package",
                kind="table_absent",
            )
        row = exact.get(tuple(normalized[f] for f in spec.key_fields))
        if row is not None:
            return LookupResult(
                latency_us=float(row["latency_us"]),
                match_type="exact",
                source_id=str(row["source_id"]),
                key=normalized,
                table=table_name,
            )
        if not self.policy.interpolate or not spec.axes:
            raise MissingOperatorDataError(
                table_name,
                normalized,
                "exact record missing and interpolation is disabled",
                kind="interpolation_disabled",
            )
        discrete = tuple(normalized[f] for f in spec.discrete_fields)
        grid = self._grids[table_name].get(discrete)
        if grid is None:
            available = self._describe_discrete(table_name, spec)
            raise MissingOperatorDataError(
                table_name,
                normalized,
                f"no rows share the discrete key {dict(zip(spec.discrete_fields, discrete))}; "
                f"available discrete keys: {available}",
                kind="discrete_key",
            )
        latency, sources, flags = self._resolve(
            spec,
            list(spec.axes),
            grid,
            normalized,
            table_name,
            scaler or self.analytical_scaler,
        )
        match_type = "extrapolated" if "extrapolated" in flags else "interpolated"
        source_id = (
            "+".join(sorted(sources)) if len(sources) > 1 else next(iter(sources))
        )
        return LookupResult(
            latency_us=latency,
            match_type=match_type,
            source_id=source_id,
            key=normalized,
            table=table_name,
            detail={"flags": sorted(flags)},
        )

    def axis_values(
        self, table_name: str, key: Mapping[str, Any], axis: str
    ) -> list[Any]:
        """Measured values of ``axis`` for the discrete part of ``key`` (diagnostics)."""
        spec = TABLE_SPECS[table_name]
        normalized = normalize_query_key(table_name, {**key, axis: key.get(axis, 0)})
        discrete = tuple(normalized[f] for f in spec.discrete_fields)
        values: set[Any] = set()
        for row in self.package.tables.get(table_name, ()):
            if tuple(row[f] for f in spec.discrete_fields) == discrete:
                values.add(row[axis])
        return sorted(values)

    # -- internals ---------------------------------------------------------

    def _describe_discrete(
        self, table_name: str, spec: TableSpec
    ) -> list[dict[str, Any]]:
        keys = list(self._grids[table_name])[:8]
        return [dict(zip(spec.discrete_fields, key)) for key in keys]

    def _resolve(
        self,
        spec: TableSpec,
        axes: list[AxisSpec],
        node: Any,
        key: Mapping[str, Any],
        table_name: str,
        scaler: AnalyticalScaler | None,
    ) -> tuple[float, set[str], set[str]]:
        if not axes:
            row = node
            return float(row["latency_us"]), {str(row["source_id"])}, set()
        axis, rest = axes[0], axes[1:]
        target = key[axis.name]
        if target in node:
            return self._resolve(spec, rest, node[target], key, table_name, scaler)
        values = sorted(node)
        lower = [v for v in values if v < target]
        upper = [v for v in values if v > target]
        if lower and upper:
            lo, hi = lower[-1], upper[0]
            key_lo = {**key, axis.name: lo} if self.bind_analytical_axes else key
            key_hi = {**key, axis.name: hi} if self.bind_analytical_axes else key
            lat_lo, src_lo, flag_lo = self._resolve(
                spec, rest, node[lo], key_lo, table_name, scaler
            )
            lat_hi, src_hi, flag_hi = self._resolve(
                spec, rest, node[hi], key_hi, table_name, scaler
            )
            weight = _blend_weight(axis, lo, hi, target)
            if self.policy.interpolation_space == "analytical":
                physical = _analytical_weight(
                    scaler, table_name, key, axis.name, lo, hi
                )
                if physical is not None:
                    weight = physical
                    flag_lo |= {"analytical_interpolated"}
                else:
                    flag_lo |= {"axis_interpolation_fallback"}
            latency = lat_lo + weight * (lat_hi - lat_lo)
            return latency, src_lo | src_hi, flag_lo | flag_hi | {"interpolated"}
        # Out of range on this axis.
        mode = self.policy.extrapolate
        if mode == "none":
            raise MissingOperatorDataError(
                table_name,
                key,
                f"{axis.name}={target} outside measured range {values[0]}..{values[-1]} "
                "and extrapolation is disabled",
                kind="extrapolation_disabled",
            )
        boundary = values[-1] if upper == [] else values[0]
        ratio = float(target) / float(boundary) if boundary else 1.0
        max_ratio = axis.max_extrapolation_ratio or self.policy.max_extrapolation_ratio
        if ratio > max_ratio or ratio < 1.0 / max_ratio:
            raise MissingOperatorDataError(
                table_name,
                key,
                f"{axis.name}={target} is {ratio:.2f}x the measured boundary {boundary}; "
                f"exceeds max_extrapolation_ratio={max_ratio}",
                kind="out_of_range",
            )
        boundary_key = (
            {**key, axis.name: boundary} if self.bind_analytical_axes else key
        )
        latency, sources, flags = self._resolve(
            spec, rest, node[boundary], boundary_key, table_name, scaler
        )
        flags = flags | {"extrapolated"}
        if mode == "hold":
            return latency, sources, flags | {"held"}
        if mode == "empirical":
            alpha = self._fit_scaling_exponent(
                spec, rest, node, key, axis.name, table_name, scaler
            )
            if alpha is not None and ratio > 1.0:
                latency *= ratio**alpha
                return latency, sources, flags | {"empirical_scaled"}
            # Fall through to analytical when fitting fails.
            mode = "analytical"
        if mode == "analytical" and scaler is not None:
            growth = self._analytical_growth(
                table_name, key, axis.name, boundary, scaler
            )
            if growth is not None:
                return latency * growth, sources, flags | {"analytical_scaled"}
        # ``scale`` (or ``analytical`` without a usable model): work grows with
        # the axis value on logarithmic axes; below the boundary the fixed cost
        # dominates, so only scale upward.
        if axis.scale == "log" and ratio > 1.0:
            latency *= ratio
        return latency, sources, flags | {"linear_scaled"}

    @staticmethod
    def _analytical_growth(
        table_name: str,
        key: Mapping[str, Any],
        axis_name: str,
        boundary: Any,
        scaler: AnalyticalScaler,
    ) -> float | None:
        """``analytical(target) / analytical(boundary)`` or ``None`` if unavailable."""
        boundary_key = {**key, axis_name: boundary}
        try:
            at_target = scaler(table_name, key)
            at_boundary = scaler(table_name, boundary_key)
        except Exception:
            return None
        if at_target is None or at_boundary is None:
            return None
        if (
            not (math.isfinite(at_target) and math.isfinite(at_boundary))
            or at_boundary <= 0
            or at_target <= 0
        ):
            return None
        return at_target / at_boundary

    def _fit_scaling_exponent(
        self,
        spec: TableSpec,
        rest_axes: list[AxisSpec],
        node: Any,
        key: Mapping[str, Any],
        axis_name: str,
        table_name: str,
        scaler: AnalyticalScaler | None,
    ) -> float | None:
        """Fit ``latency ~ value^alpha`` from the upper measured points on *axis_name*.

        Returns the exponent *alpha*, or ``None`` when fewer than 3 points are
        available (the fit would be unreliable).  Only the top quarter of the
        measured range is used so the exponent reflects the scaling regime the
        extrapolation continues, not early fixed-cost dominated points.
        """
        values = sorted(node)
        if len(values) < 3:
            return None
        # Use the upper quarter of the range (at least 3 points).
        quarter = max(3, len(values) // 4)
        upper = values[-quarter:]
        log_vals: list[float] = []
        log_lats: list[float] = []
        for v in upper:
            if v <= 0:
                continue
            try:
                sample_key = {**key, axis_name: v} if self.bind_analytical_axes else key
                lat, _, _ = self._resolve(
                    spec, rest_axes, node[v], sample_key, table_name, scaler
                )
            except Exception:
                continue
            if lat <= 0 or not math.isfinite(lat):
                continue
            log_vals.append(math.log(float(v)))
            log_lats.append(math.log(lat))
        if len(log_vals) < 3:
            return None
        # Least-squares fit of log(lat) = alpha * log(val) + c.
        n = len(log_vals)
        sx = sum(log_vals)
        sy = sum(log_lats)
        sxx = sum(x * x for x in log_vals)
        sxy = sum(x * y for x, y in zip(log_vals, log_lats))
        denom = n * sxx - sx * sx
        if abs(denom) < 1e-12:
            return None
        alpha = (n * sxy - sx * sy) / denom
        # Clamp: negative alpha is nonsensical for work-growing axes, and
        # alpha > 1.0 should use the roofline model instead.
        return None if alpha > 1.0 else max(0.0, alpha)


def _analytical_weight(scaler, table, key, axis, lo, hi):
    if scaler is None:
        return None
    values = [scaler(table, {**key, axis: value}) for value in (lo, hi, key[axis])]
    if any(value is None or not math.isfinite(value) for value in values):
        return None
    lower, upper, target = values
    if upper <= lower:
        return None
    weight = (target - lower) / (upper - lower)
    return min(1.0, max(0.0, weight)) if -1e-12 <= weight <= 1 + 1e-12 else None


def _blend_weight(axis: AxisSpec, lo: Any, hi: Any, target: Any) -> float:
    if axis.scale == "log" and lo > 0 and hi > 0 and target > 0:
        return (math.log(target) - math.log(lo)) / (math.log(hi) - math.log(lo))
    return (float(target) - float(lo)) / (float(hi) - float(lo))
