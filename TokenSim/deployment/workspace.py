"""Peak simultaneous input, output and residual storage of compiled layers."""

from collections import defaultdict
from math import ceil

from TokenSim.config.serving_domains import resolve_worker_config
from TokenSim.hardware.device import dtype_bytes

from .tensors import SHARDED, SHARDED_INPUTS, projection_widths


def _size(model, geometry, step, tp, rows, logits):
    if step is None:
        return ceil(rows * model.hidden_size * dtype_bytes(model.activation_dtype))
    if step.name == "token_selection":
        return logits * 4
    if step.name == "router":
        return rows * model.moe.num_experts_per_tok * 8
    width = step.width
    if step.name == "qkv_proj":
        q, kv = projection_widths(model, geometry, tp)
        width = q + geometry.kv_projections * kv
    elif step.name in SHARDED:
        width = ceil(width / tp)
    if step.name in {"lm_head", "logit_softcap"}:
        rows = logits
    if step.binding.experts and not step.fused_experts:
        rows *= min(len(step.binding.experts), model.moe.num_experts_per_tok)
    return ceil(rows * width * dtype_bytes(model.activation_dtype))


def _layer(model, geometry, steps, pools, rows, logits):
    # Every producer has one resident buffer per physical shard. A consumer
    # on another device holds its copy from arrival through its last use.
    intervals = defaultdict(dict)

    def retain(device, key, begin, end, size):
        buffers = intervals[device]
        if key in buffers:
            start, stop, capacity = buffers[key]
            begin, end, size = min(begin, start), max(end, stop), max(size, capacity)
        buffers[key] = begin, end, size

    last_use = {
        source: consumer
        for consumer, step in enumerate(steps)
        for source in step.parents
    }
    for index, step in enumerate(steps):
        pool = pools[step.binding.pool]
        size = _size(model, geometry, step, pool.tp, rows, logits)
        # A module can produce a hidden-size output while its intermediate
        # projections are wider. Include the live internal activations.
        temporary = 0
        if step.binding.experts or step.name == "shared_experts":
            replicas = (
                1
                if step.name == "shared_experts"
                else min(len(step.binding.experts), model.moe.num_experts_per_tok)
            )
            channels = ceil(
                model.moe_intermediate_size / (1 if pool.ep > 1 else pool.tp)
            )
            temporary = ceil(
                rows
                * replicas
                * channels
                * (model.ffn_projection_count + 1)
                * dtype_bytes(model.activation_dtype)
            )
        elif step.name == "router":
            temporary = ceil(rows * step.width * dtype_bytes(model.activation_dtype))
        for device in step.binding.devices:
            retain(device, (index, pool.tp), index, last_use.get(index, index), size)
            if temporary:
                retain(device, (index, "scratch"), index, index, temporary)
            for parent in step.parents:
                source = steps[parent] if parent >= 0 else None
                if source is None and step.name == "embedding":
                    retain(device, (-1, 1), index, index, rows * 4)
                    continue
                dest_tp = pool.tp if step.name in SHARDED_INPUTS else 1
                amount = _size(model, geometry, source, dest_tp, rows, logits)
                if step.name == "lm_head":
                    amount = _size(model, geometry, source, dest_tp, logits, logits)
                if source is not None:
                    src_pool = pools[source.binding.pool]
                    if device in source.binding.devices and (
                        source.name not in SHARDED
                        or (
                            dest_tp == src_pool.tp
                            and source.binding.devices == step.binding.devices
                        )
                    ):
                        continue
                retain(device, (parent, dest_tp), index, index, amount)
    for device, buffers in intervals.items():
        changes = [0] * (len(steps) + 1)
        for begin, end, size in buffers.values():
            changes[begin] += size
            changes[end + 1] -= size
        live = peak = 0
        for change in changes:
            live += change
            peak = max(peak, live)
        yield device, peak


def workspace(model, deployment, phases, config):
    """An independent owner can keep a batch live while another owner runs."""
    by_owner = defaultdict(dict)
    pools = deployment.pools
    for phase in phases:
        settings = resolve_worker_config(
            config, pools[phase.owner].simulation_overrides
        )
        rows = (
            settings.max_num_batched_tokens
            or settings.max_num_seqs * model.max_position_embeddings
        )
        logits = min(
            rows,
            settings.max_num_seqs * (1 + (settings.mtp_num_speculative_tokens or 0)),
        )
        replicas = pools[phase.owner].dp
        seen = set()
        for i, steps in enumerate(phase.steps):
            geometry = model.attention_geometry(i)
            signature = (id(steps), geometry)
            if signature in seen:
                continue
            seen.add(signature)
            shared = {
                d
                for step in steps
                if step.binding.pool not in phase.kv_pools
                for d in step.binding.devices
            }
            for device, peak in _layer(model, geometry, steps, pools, rows, logits):
                count = replicas if device in shared else 1
                owners = by_owner[device]
                owners[phase.owner] = max(owners.get(phase.owner, 0), count * peak)
    return {d: sum(v.values()) for d, v in by_owner.items()}
