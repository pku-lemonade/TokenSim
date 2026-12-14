"""Translate existing cluster assignments into operation placement rules."""

from __future__ import annotations

from .selectors import Rule


def protocol_rules(cluster, model, rules):
    """Apply model-dependent defaults of the legacy expert protocol."""
    if not (cluster.af.enabled and model.is_moe):
        return rules
    attention, _ = cluster.af_domains
    if cluster.af.execution_protocol == "partial_return":
        rules += (Rule(attention.name, "decode", "combine"),)
    if cluster.af.router_location == "a":
        rules += (Rule(attention.name, "decode", "router"),)
    return rules
