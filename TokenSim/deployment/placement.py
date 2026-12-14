"""Resolve an immutable placement once, before scheduling any requests."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import groupby
from typing import TYPE_CHECKING

from TokenSim.config.cache_config import stage_layer_range
from TokenSim.config.validation import integer
from TokenSim.errors import ConfigurationError
from TokenSim.model import ModelSpec, Operation, operations
from TokenSim.moe.placement import _assign_experts

from .cluster_input import protocol_rules
from .selectors import PHASES, Rule, select

if TYPE_CHECKING:
    from .definition import Deployment, Pool


@dataclass(frozen=True, slots=True)
class Binding:
    operation: Operation
    rule: Rule
    stage: int
    ranks: tuple[int, ...]
    devices: tuple[int, ...]
    experts: tuple[int, ...] = ()

    @property
    def eligible_pools(self) -> tuple[str, ...]:
        return (self.pool, *self.rule.alternatives)

    @property
    def pool(self) -> str:
        return self.rule.pool


LayerBindings = tuple[tuple[Binding, ...], ...]


@dataclass(frozen=True, slots=True)
class Placement:
    """Layer templates indexed by phase and logical layer."""

    prefill: LayerBindings
    decode: LayerBindings
    alternatives: tuple[tuple[str, str, LayerBindings], ...] = ()

    def layer(
        self, phase: str, layer: int, *, pool: str | None = None
    ) -> tuple[Binding, ...]:
        if phase not in PHASES:
            raise ConfigurationError(f"unknown phase {phase!r}")
        layers = self.prefill if phase == "prefill" else self.decode
        if integer(layer, "layer") >= len(layers):
            raise ConfigurationError(f"layer {layer} outside {phase} placement")
        if pool is None:
            return layers[layer]
        for p, name, choices in self.alternatives:
            if phase == p and pool == name:
                return choices[layer]
        bindings = tuple(b for b in layers[layer] if b.pool == pool)
        if not bindings:
            raise ConfigurationError(
                f"pool {pool!r} has no work in {phase} layer {layer}"
            )
        return bindings

    def lookup(
        self,
        phase: str,
        layer: int,
        operation: str,
        expert: int | None = None,
        *,
        pool: str | None = None,
    ) -> Binding:
        if expert is not None:
            integer(expert, "expert")
        found = [
            item
            for item in self.layer(phase, layer, pool=pool)
            if item.operation.name == operation
            and (expert is None or expert in item.experts)
        ]
        if not found:
            raise ConfigurationError(
                f"no binding for {phase} layer {layer} {operation} expert {expert}"
            )
        if len(found) > 1:
            raise ConfigurationError(
                f"select an expert for {phase} layer {layer} {operation}"
            )
        return found[0]


def _expert_bindings(pool, stage, op, assignments):
    """Distribute only the experts selected for this pool across its stage ranks."""
    experts = sorted(assignments)
    ranks = pool.stage_ranks(stage)
    by_rank = _assign_experts(
        strategy=pool.expert_placement_strategy,
        num_experts=len(experts),
        ep_rank_count=pool.ep,
    )
    for ep, indices in by_rank.items():
        if not indices:
            continue
        eligible = (
            tuple(rank for rank in ranks if pool.expert_ranks[rank] == ep)
            if pool.expert_ranks is not None
            else ranks[ep :: pool.ep]
        )
        devices = tuple(pool.devices[i] for i in eligible)
        for rule, batch in groupby(indices, lambda i: assignments[experts[i]]):
            yield Binding(
                op, rule, stage, eligible, devices, tuple(experts[i] for i in batch)
            )


def _stage_table(pool: Pool, count: int):
    return tuple(
        stage
        for stage in range(pool.pp)
        for _ in stage_layer_range(count, pool.pp, stage, pool.layer_counts)
    )


def _bind(pools, selected):
    for op, matches in groupby(selected, lambda row: row[0]):
        if op.name == "routed_experts":
            assignments = {}
            for _, rule, stage, group in matches:
                experts = assignments.setdefault((rule.pool, stage), {})
                experts.update(dict.fromkeys(group, rule))
            for (name, stage), experts in assignments.items():
                yield from _expert_bindings(pools[name], stage, op, experts)
        else:
            _, rule, stage, _ = next(matches)
            pool = pools[rule.pool]
            ranks = pool.stage_ranks(stage)
            yield Binding(op, rule, stage, ranks, tuple(pool.devices[i] for i in ranks))


def resolve(deployment: Deployment, model: ModelSpec) -> Placement:
    layers = operations(model)
    pools = deployment.pools
    stages = {name: _stage_table(pool, len(layers)) for name, pool in pools.items()}
    rules = deployment.rules
    if deployment.cluster is not None:
        rules = protocol_rules(deployment.cluster, model, rules)
    phases = (
        PHASES
        if deployment.cluster is None
        else tuple(dict.fromkeys(r.phase for r in rules))
    )
    # Equal layer definitions on the same pipeline stage see identical rules
    # unless a rule explicitly selects layer numbers.
    first, indices = [], []
    if any(rule.layers is not None for rule in rules):
        first = indices = range(len(layers))
    else:
        representatives = {}
        for i, layer in enumerate(layers):
            key = (id(layer), tuple(stage[i] for stage in stages.values()))
            if key not in representatives:
                representatives[key] = len(first)
                first.append(i)
            indices.append(representatives[key])
    cells = select(rules, layers, model.moe.num_experts, phases, first)
    templates = {}
    result = {phase: [] for phase in PHASES}
    alternatives = {}

    def bind(key):
        if key not in templates:
            templates[key] = tuple(_bind(pools, key))
        return templates[key]

    for (phase, i), selected in groupby(cells, lambda row: row[:2]):
        key = tuple(
            (op, rule, stages[rule.pool][i], group)
            for _, _, op, group, rule in selected
        )
        result[phase].append(bind(key))
        # Alternative domains serve the entire phase with their own layouts.
        rule = key[0][1]
        for name in rule.alternatives:
            other = (rule.pool, *(p for p in rule.alternatives if p != name))
            alternate = replace(rule, pool=name, alternatives=other)
            row = tuple(
                (op, alternate, stages[name][i], group) for op, _, _, group in key
            )
            alternatives.setdefault((phase, name), []).append(bind(row))

    def expand(rows):
        return tuple(rows[index] for index in indices) if rows else ()

    return Placement(
        expand(result["prefill"]),
        expand(result["decode"]),
        tuple(
            (phase, name, expand(rows)) for (phase, name), rows in alternatives.items()
        ),
    )


def physical_layers(deployment, placement):
    """Intern aliases for execution while preserving the user's rules for inspection."""
    if deployment.cluster is not None:
        return placement.prefill, placement.decode
    layouts = {}
    names = {}
    count = len(placement.prefill)
    for name, pool in deployment.pools.items():
        key = (
            pool.devices,
            pool.tp,
            pool.dp,
            pool.ep,
            pool.expert_placement_strategy,
            pool.batching,
            _stage_table(pool, count),
        )
        names[name] = layouts.setdefault(key, name)
    templates = {}

    def bind(layer):
        if id(layer) in templates:
            return templates[id(layer)]
        result = []
        assignments = {}
        for binding in layer:
            if binding.pool != names[binding.pool]:
                binding = replace(
                    binding, rule=replace(binding.rule, pool=names[binding.pool])
                )
            if binding.experts:
                key = (binding.pool, binding.ranks)
                if key in assignments:
                    idx = assignments[key]
                    earlier = result[idx]
                    result[idx] = replace(
                        earlier,
                        experts=tuple(sorted(earlier.experts + binding.experts)),
                    )
                    continue
                assignments[key] = len(result)
            result.append(binding)
        templates[id(layer)] = tuple(result)
        return templates[id(layer)]

    return tuple(bind(layer) for layer in placement.prefill), tuple(
        bind(layer) for layer in placement.decode
    )
