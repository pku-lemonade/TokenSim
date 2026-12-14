"""Placement selectors, ordered by inclusion of the work they actually match."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from TokenSim.config.validation import integer
from TokenSim.errors import ConfigurationError

PHASES = ("prefill", "decode")


def _span(value, name):
    if isinstance(value, (tuple, list)):
        if len(value) == 2:
            start, stop = (integer(v, name) for v in value)
            if start < stop:
                return range(start, stop)
        raise ConfigurationError(f"{name} requires a nonempty [start, stop) range")
    index = integer(value, name)
    return range(index, index + 1)


@dataclass(frozen=True, slots=True)
class Rule:
    pool: str
    phase: str | None = None
    operation: str | None = None
    layers: range | None = None
    experts: range | None = None
    alternatives: tuple[str, ...] = ()

    @property
    def selector(self) -> str:
        parts = [self.phase or "*", self.operation or "*"]
        for name, span in (("layers", self.layers), ("experts", self.experts)):
            if span is not None:
                parts.append(f"{name}[{span.start}:{span.stop}]")
        return ".".join(parts)

    def matches(self, phase, layer, operation, expert):
        return (
            (self.phase is None or phase == self.phase)
            and (self.layers is None or layer in self.layers)
            and (
                self.operation is None
                or self.operation in (operation.name, operation.group)
            )
            and (self.experts is None or expert is not None and expert in self.experts)
        )


def parse_rules(placement, pools) -> tuple[Rule, ...]:
    if not isinstance(placement, Mapping) or not placement:
        raise ConfigurationError("placement requires a nonempty mapping")

    rules = []

    def add(pool, operation=None, phase=None, **selectors):
        if not isinstance(pool, str) or pool not in pools:
            raise ConfigurationError(f"placement references unknown pool {pool!r}")
        if operation is not None and (not isinstance(operation, str) or not operation):
            raise ConfigurationError("placement operation must be a nonempty name")
        if phase is not None and phase not in PHASES:
            raise ConfigurationError(f"unknown placement phase {phase!r}")
        rules.append(Rule(pool, phase, operation, **selectors))

    for key, value in placement.items():
        if not isinstance(key, str):
            raise ConfigurationError("placement selectors must be named")
        if key == "rules":
            continue
        if key in PHASES and isinstance(value, Mapping):
            if not value:
                raise ConfigurationError(f"empty placement for {key}")
            for name, pool in value.items():
                if not isinstance(name, str):
                    raise ConfigurationError(f"invalid operation under {key}")
                add(pool, None if name == "default" else name, key)
        elif key in PHASES:
            add(value, phase=key)
        else:
            add(value, None if key == "default" else key)
    entries = placement.get("rules", ())
    if not isinstance(entries, (tuple, list)):
        raise ConfigurationError("placement.rules must be an array")
    for i, entry in enumerate(entries):
        context = f"placement.rules[{i}]"
        if not isinstance(entry, Mapping):
            raise ConfigurationError(f"{context} must be a mapping")
        values = dict(entry)
        for axis in ("layer", "expert"):
            plural = axis + "s"
            if axis in values and plural in values:
                raise ConfigurationError(f"{context} includes both {axis} and {plural}")
            if axis in values or plural in values:
                raw = values.pop(axis if axis in values else plural)
                values[plural] = _span(raw, f"{context}.{plural}")
        unknown = set(values) - {"pool", "phase", "operation", "layers", "experts"}
        if unknown or "pool" not in values:
            raise ConfigurationError(
                f"{context} requires a pool and valid selectors, got {list(entry)}"
            )
        add(**values)
    return tuple(sorted(set(rules), key=lambda r: (r.selector, r.pool)))


def select(rules, layers, num_experts, phases=PHASES):
    """Resolve cells of identical expert membership together, independent of rule order."""
    boundaries = {0, num_experts}
    names = {s for layer in layers for op in layer for s in (op.name, op.group)}
    for rule in rules:
        if rule.operation is not None and rule.operation not in names:
            for layer in layers:
                for op in layer:
                    if any(item[0] == rule.operation for item in op.preprocessing):
                        raise ConfigurationError(
                            f"{rule.selector} is fused with {op.name} and cannot be placed separately"
                        )
            raise ConfigurationError(f"unknown operation in {rule.selector}")
        if rule.layers is not None and rule.layers.stop > len(layers):
            raise ConfigurationError(f"layer outside model in {rule.selector}")
        if rule.experts is not None:
            if rule.experts.stop > num_experts:
                raise ConfigurationError(f"expert outside model in {rule.selector}")
            boundaries.update((rule.experts.start, rule.experts.stop))
    edges = sorted(boundaries)
    groups = tuple(range(a, b) for a, b in zip(edges, edges[1:]))

    # A rule's scope includes the phase and the layers where an operation
    # exists. Counting specified fields loses intersections on mixed models.
    scopes = {rule: set() for rule in rules}
    cells = []
    for phase in phases:
        for index, layer in enumerate(layers):
            for op in layer:
                for group in groups if op.name == "routed_experts" else (None,):
                    expert = group.start if group is not None else None
                    matches = []
                    for rule, scope in scopes.items():
                        if rule.matches(phase, index, op, expert):
                            matches.append(rule)
                            scope.add(len(cells))
                    cells.append((phase, index, op, group, tuple(matches)))

    for rule, scope in scopes.items():
        if not scope:
            raise ConfigurationError(f"{rule.selector} matches no work in this model")
    winners = {}
    for phase, index, op, group, matches in cells:
        if matches not in winners:
            remaining = [
                r for r in matches if not any(scopes[s] < scopes[r] for s in matches)
            ]
            if len({r.pool for r in remaining}) != 1:
                detail = ", ".join(f"{r.selector} -> {r.pool}" for r in remaining)
                target = f"{phase}, layer {index}, operation {op.name}"
                if group is not None:
                    target += f", experts [{group.start}, {group.stop})"
                if not remaining:
                    raise ConfigurationError(f"missing placement for {target}")
                raise ConfigurationError(f"ambiguous placement for {target}: {detail}")
            winners[matches] = remaining[0]
        yield phase, index, op, group, winners[matches]
