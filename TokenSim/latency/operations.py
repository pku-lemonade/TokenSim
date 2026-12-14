"""Price a placed operation with the same lookups as an aggregated forward."""

from dataclasses import replace
from math import ceil
from functools import cached_property

from TokenSim.config.cache_config import local_kv_heads
from TokenSim.deployment.tensors import projection_widths
from TokenSim.errors import ConfigurationError
from TokenSim.latency import effective_fallback
from TokenSim.latency.operator_table.communication import collective_model_for
from TokenSim.latency.operator_table.queries import OperatorQueries
from TokenSim.latency.operator_table.resolver import OperatorResolver
from TokenSim.latency.operator_table.stats import OperatorEstimate


class OperationCosts(OperatorQueries):
    """One immutable shape context per device, attention geometry and rank layout."""

    def __init__(self, model, geometry, window, tp, resolver):
        self.resolver = resolver
        self.geometry = geometry
        self.model = replace(
            model,
            attention_windows=(),
            attention_geometries=(),
            sliding_window=window,
            head_dim=geometry.head_dim,
            num_key_value_heads=geometry.num_key_value_heads,
            k_eq_v=geometry.k_eq_v,
        )
        self.fallback = resolver.fallback
        self.tp = tp
        self.heads_local = model.num_attention_heads // tp
        self.analytical_reference_us = resolver.analytical_reference_us
        self.sources = {}
        self.bind_expert_costs(model)

    @cached_property
    def kv_heads_local(self):
        return local_kv_heads(self.model.num_key_value_heads, self.tp)

    def query(self, table, key):
        return self._track(self.resolver.query(table, key))

    def query_moe(self, key, distributions):
        return self._track(self.resolver.query_moe(key, distributions))

    def _track(self, item):
        self.sources[item.source_id, item.match_type] = item.match_type
        return item

    def estimate(self, step, rows, shape, expert_counts):
        self.sources.clear()
        duration, component = self._price(step, rows, shape, expert_counts)
        components = (
            ((component, duration),) if isinstance(component, str) else component
        )
        matches = set(self.sources.values())
        match = next(iter(matches)) if len(matches) == 1 else "mixed"
        return (
            OperatorEstimate(
                duration,
                match,
                "+".join(dict.fromkeys(source for source, _ in self.sources)),
            ),
            components,
        )

    def _price(self, step, rows, shape, expert_counts):
        model = self.model
        op = step.binding.operation
        name = op.name
        hidden = model.hidden_size
        tp = self.tp
        if name == "attention_kernel":
            return self.attention_cost(shape), "attention"
        if name == "qkv_proj":
            h = model.head_dim
            q, kv = projection_widths(model, self.geometry, tp)
            us = self.gemm(
                rows,
                q + (1 if model.k_eq_v else 2) * kv,
                hidden,
                dtype=op.weights[0].dtype,
            )
            preprocessing = 0.0
            for norm, _, _ in op.preprocessing:
                if norm == "rope":
                    preprocessing += self.elementwise("rope", rows, q + kv)
                else:
                    count = (
                        self.heads_local if norm == "q_norm" else self.kv_heads_local
                    )
                    preprocessing += self.elementwise("rmsnorm", rows * count, h)
            return us + preprocessing, (("gemm", us), ("elementwise", preprocessing))
        if name == "routed_experts":
            if step.fused_experts:
                return (
                    self.routed_experts(rows, tp).latency_us
                    + self.shared_experts(rows, tp=tp),
                    "moe",
                )
            # One matrix pair per selected expert. A fused MoE table cannot
            # price a subset of its expert assignments.
            width = ceil(model.moe_intermediate_size / tp)
            dtype = op.weights[0].dtype
            us = 0.0
            for expert in step.binding.experts:
                n = expert_counts.get(expert, 0)
                if n:
                    us += self.gemm(
                        n, model.ffn_projection_count * width, hidden, dtype=dtype
                    )
                    if model.gated:
                        us += self.elementwise("swiglu", n, width)
                    us += self.gemm(n, hidden, width, dtype=dtype)
            return us, "moe"
        if name == "shared_experts":
            return self.shared_experts(rows, tp=tp), "moe"
        if name in ("gate_proj", "up_proj", "down_proj", "o_proj", "router", "lm_head"):
            weight = op.weights[0]
            n, k = weight.shape
            if name in ("down_proj", "o_proj"):
                k = ceil(k / tp)
            elif name != "router":
                n = ceil(n / tp) * len(step.outputs)
            us = self.gemm(rows, n, k, dtype=weight.dtype)
            return us, "lm_head" if name == "lm_head" else "gemm"

        if name.endswith("_norm"):
            operation = "rmsnorm"
        elif name.endswith("_residual") or name == "combine":
            operation = "residual_add"
        elif name == "activation":
            operation = model.activation
            hidden = ceil(model.intermediate_size / tp)
        elif name.endswith("_scale"):
            operation = "scale"
        elif name == "embedding":
            operation = "embedding_lookup"
        elif name == "logit_softcap":
            operation = name
            hidden = ceil(model.vocab_size / tp)
        elif name == "token_selection":
            operation = "argmax"
            hidden = model.vocab_size
        else:
            raise ConfigurationError(f"no cost for placed {name}")
        component = (
            "lm_head"
            if name in {"final_norm", "logit_softcap", "token_selection"}
            else "elementwise"
        )
        return self.elementwise(operation, rows, hidden), component


class PlacementCosts:
    def __init__(self, engine):
        self.model = engine.model_spec
        self.contexts = {}
        self.resolvers = {}
        self.links = {}
        config = engine.config
        fallback = effective_fallback(
            config.latency_backend_type, config.latency_fallback
        )
        for worker in engine.workers:
            device = engine.hardware.device(worker.hardware)
            backend = getattr(worker, "latency_backend", None)
            if isinstance(backend, OperatorResolver):
                resolver = backend
                link = worker.collective_model
            else:
                package = (
                    engine.hardware.operator_package(
                        worker.hardware, config.operator_backend
                    )
                    if fallback != "analytical_only"
                    else None
                )
                resolver = OperatorResolver(
                    device=device,
                    package=package,
                    fallback=fallback,
                    gated=self.model.gated,
                )
                link = collective_model_for(
                    device,
                    engine.placement,
                    engine.hardware.links,
                    package,
                    fallback=fallback,
                    missing_report=resolver.stats.missing,
                )
                worker.missing_report = resolver.stats.missing
                worker.operation_resolver = resolver
            self.resolvers[worker.id] = resolver
            self.links[worker.id] = link

    def for_rank(self, worker, tp, layer):
        geometry = self.model.attention_geometry(layer)
        window = self.model.attention_window(layer)
        key = (worker, tp, geometry, window)
        if key not in self.contexts:
            self.contexts[key] = OperationCosts(
                self.model, geometry, window, tp, self.resolvers[worker]
            )
        return self.contexts[key]
