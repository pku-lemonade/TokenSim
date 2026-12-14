"""KV layout transfers and per-layer payloads for windowed attention."""

from collections import defaultdict
from math import ceil

from TokenSim.block.ranges import MissingKV
from TokenSim.config.cache_config import local_kv_heads
from TokenSim.hardware.device import dtype_bytes


def payload_bytes(cache, missing):
    """Transfer the valid rows of the local TP and PP shard only."""
    if len(missing.by_window) == 1:
        return ceil(missing.tokens * cache.size_per_token)
    model = cache.model_spec
    tp = cache.parallel_config.tensor_parallel_size
    elements = 0
    for layer in cache._layer_ids:
        geometry = model.attention_geometry(layer)
        if model.attention_type == "mla":
            width = model.kv_dim
        elif model.kv_cache_dim is not None:
            width = 2 * model.kv_dim // tp
        else:
            heads = local_kv_heads(geometry.num_key_value_heads, tp)
            width = 2 * heads * geometry.head_dim
        elements += missing.by_window[model.attention_window(layer)] * width
    return ceil(elements * dtype_bytes(model.kv_cache_dtype))


def kv_transfers(plan, model, source_replica, target_replica, tokens):
    """Group KV head copies by physical endpoints, across pipeline stages."""
    from .tensors import Copy, copies, _head_copies

    totals = defaultdict(int)
    for layer in range(model.num_layers):
        window = model.attention_window(layer)
        rows = (
            tokens.by_window[window]
            if isinstance(tokens, MissingKV)
            else min(tokens, window) if window else tokens
        )
        if not rows:
            continue

        def ranks(phase, replica):
            binding = plan.placement.lookup(phase, layer, "attention_kernel")
            pool = plan.deployment.pools[binding.pool]
            start = replica * pool.tp
            return tuple(
                plan.worker_ids[i] for i in binding.devices[start : start + pool.tp]
            )

        sources = ranks("prefill", source_replica)
        targets = ranks("decode", target_replica)
        geometry = model.attention_geometry(layer)
        heads = geometry.num_key_value_heads
        if model.kv_cache_dim is not None or model.attention_type == "mla":
            replicated = model.attention_type == "mla"
            size = ceil(
                rows * model.kv_elements_per_token() * dtype_bytes(model.kv_cache_dtype)
            )
            for copy in copies(
                sources,
                targets,
                size,
                src_sharded=not replicated,
                dst_sharded=not replicated,
            ):
                totals[copy.source, copy.target] += copy.nbytes
            continue
        per_head = ceil(
            rows * 2 * geometry.head_dim * dtype_bytes(model.kv_cache_dtype)
        )
        _head_copies(totals, sources, targets, heads, per_head)
    return tuple(Copy(src, dst, size) for (src, dst), size in totals.items())
