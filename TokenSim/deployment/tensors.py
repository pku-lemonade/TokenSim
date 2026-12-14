"""Tensor layouts, activation copies and physical memory for placed operations."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from math import ceil

from TokenSim.config.cache_config import local_kv_heads
from TokenSim.errors import ConfigurationError
from TokenSim.hardware.device import dtype_bytes
from .kv import kv_transfers as kv_transfers
from .placement import Binding
from TokenSim.model import Operation

# Column-parallel projections and intermediate activations own disjoint columns.
# Row-parallel projections produce replicas after their reduction.
SHARDED = frozenset(
    {
        "qkv_proj",
        "attention_kernel",
        "gate_proj",
        "up_proj",
        "activation",
        "lm_head",
        "logit_softcap",
    }
)
SHARDED_INPUTS = frozenset(
    {"attention_kernel", "o_proj", "activation", "down_proj", "logit_softcap"}
)
REDUCE = frozenset({"o_proj", "down_proj", "embedding", "shared_experts"})


@dataclass(frozen=True, slots=True)
class Copy:
    source: int
    target: int
    nbytes: int


def copies(source, target, nbytes, *, src_sharded, dst_sharded):
    """Intersect consecutive tensor ranges, preferring a local replica."""
    if source == target and src_sharded == dst_sharded:
        return ()
    result = []
    for j, dst in enumerate(target):
        start, end = (
            (nbytes * j // len(target), nbytes * (j + 1) // len(target))
            if dst_sharded
            else (0, nbytes)
        )
        if not src_sharded:
            if dst not in source and start < end:
                result.append(Copy(source[j % len(source)], dst, end - start))
            continue
        for i, src in enumerate(source):
            if src == dst:
                continue
            overlap = min(end, nbytes * (i + 1) // len(source)) - max(
                start, nbytes * i // len(source)
            )
            if overlap > 0:
                result.append(Copy(src, dst, overlap))
    return tuple(result)


@dataclass(frozen=True, slots=True)
class Instruction:
    binding: Binding
    parents: tuple[int, ...]
    # The names identify logical results produced by this launch.
    outputs: tuple[str, ...]

    @property
    def fused_experts(self):
        return self.name == "routed_experts" and "combine" in self.outputs

    def gathers_logits(self, model):
        return self.name == "logit_softcap" or (
            self.name == "lm_head" and not model.block_layout.logit_softcap
        )

    @property
    def consumer(self):
        # A complete module consumes input rows. An expert shard consumes
        # individual assignments after the top-k expansion.
        return "combine" if self.fused_experts else self.name

    @property
    def width(self):
        return self.binding.operation.width * (
            2 if "gate_proj" in self.outputs and "up_proj" in self.outputs else 1
        )

    @property
    def name(self):
        return self.binding.operation.name


def instructions(bindings):
    """Compile operation dependencies to compact integer slots within a layer."""
    by_name = defaultdict(list)
    by_name["input"] = [-1]
    group = []
    i = 0
    while i < len(bindings):
        binding = bindings[i]
        op = binding.operation
        outputs = (op.name,)
        if op.name == "gate_proj" and i + 1 < len(bindings):
            up = bindings[i + 1]
            if up.operation.name == "up_proj" and up.pool == binding.pool:
                outputs += ("up_proj",)
                i += 1
        if (
            op.name == "routed_experts"
            and len(binding.experts) == op.weights[0].shape[0]
        ):
            # Preserve the measured MoE kernel and its single TP reduction when
            # the entire expert module is resident on the same ranks.
            j = i + 1
            while (
                j < len(bindings)
                and bindings[j].operation.fusion == "experts"
                and bindings[j].pool == binding.pool
                and bindings[j].devices == binding.devices
            ):
                if bindings[j].operation.name == "combine":
                    outputs = tuple(b.operation.name for b in bindings[i : j + 1])
                    i = j
                    break
                j += 1
        parents = tuple(
            dict.fromkeys(index for name in op.inputs for index in by_name[name])
        )
        for name in outputs:
            by_name[name].append(len(group))
        group.append(Instruction(binding, parents, outputs))
        i += 1
    if group[-1].name in ("lm_head", "logit_softcap"):
        # Sampling consumes all vocabulary shards and commits one result per row.
        last = group[-1]
        sampling = replace(
            last.binding, operation=Operation("token_selection", (last.name,), 1)
        )
        group.append(Instruction(sampling, (len(group) - 1,), ("token_selection",)))
    return tuple(group)


@dataclass(frozen=True, slots=True)
class Budget:
    weights: int
    workspace: int
    kv_per_token: int
    available: int


def projection_widths(model, geometry, tp):
    """Size the local query and one KV projection, including replicated heads."""
    query = model.num_attention_heads // tp * geometry.head_dim
    kv = (
        model.kv_cache_dim // tp
        if model.kv_cache_dim is not None
        else local_kv_heads(geometry.num_key_value_heads, tp) * geometry.head_dim
    )
    return query, kv


def _weights(binding, pool, width):
    op = binding.operation
    for weight in op.weights:
        elements = weight.elements
        shards = pool.tp
        if op.name == "routed_experts":
            elements //= weight.shape[0]
            if pool.ep > 1:
                shards = 1
        if weight.name == "qkv_proj":
            elements = width * weight.shape[1]
            # The projection has already been partitioned by local head count.
            shards = 1
        elif (
            op.name == "router"
            or weight.name.endswith("norm")
            or len(weight.shape) == 1
        ):
            shards = 1
        partition = pool.tp if weight.name == "qkv_proj" else shards
        yield weight.name, partition, ceil(
            elements / shards * dtype_bytes(weight.dtype)
        )


def _kv_extent(model, binding, tp, rank):
    """A contiguous interval of heads, or of channels for a fixed-width cache."""
    heads = model.kv_cache_dim or binding.operation.kv.heads
    if model.kv_cache_dim and heads % tp:
        raise ConfigurationError(
            f"{binding.rule.selector} requires a divisible KV width"
        )
    start = rank * heads // tp
    return start, start + local_kv_heads(heads, tp)


def _union_size(extents):
    end = size = 0
    for lo, hi in sorted(extents):
        size += max(0, hi - max(lo, end))
        end = max(hi, end)
    return size


def budgets(model, deployment, phases, hardware, config, scratch):
    """Count physical allocations once across phases and cap every owner by its shards."""
    weights = defaultdict(dict)
    caches = defaultdict(lambda: defaultdict(set))
    # The scheduler reserves a common page number on every participating rank.
    members = defaultdict(set)
    for phase in phases:
        for layer, group in enumerate(phase.layers):
            for b in group:
                pool = deployment.pools[b.pool]
                op = b.operation
                width = ceil(op.width / pool.tp) if op.name in SHARDED else op.width
                if op.name == "qkv_proj":
                    geometry = model.attention_geometry(layer)
                    q, kv = projection_widths(model, geometry, pool.tp)
                    width = q + geometry.kv_projections * kv
                tensors = tuple(_weights(b, pool, width))
                for rank, device in zip(b.ranks, b.devices):
                    for name, partitions, amount in tensors:
                        index = None if name in ("embedding", "lm_head") else layer
                        for expert in b.experts or (None,):
                            key = (index, name, expert, partitions, rank % partitions)
                            weights[device][key] = amount
                    if op.kv is not None:
                        replica = rank // (pool.tp * pool.pp)
                        key = (phase.owner, replica, layer)
                        # Live pages with the same owner may cross a TP change.
                        # Retain the union of their local KV heads until handoff.
                        caches[device][key].add(
                            _kv_extent(model, b, pool.tp, rank % pool.tp)
                        )
                        members[phase.owner, replica].add(device)
    result = {}
    strides = defaultdict(int)
    for device in scratch:
        spec = hardware.device(deployment.hardware.device_at(device))
        capacity = int(
            (spec.memory_capacity_bytes.value - spec.memory_reserved_bytes.value)
            * config.gpu_memory_utilization
        )
        allocated = sum(weights[device].values())
        available = capacity - allocated - scratch[device]
        row = 0
        for (owner, replica, layer), heads in caches[device].items():
            width = (
                1
                if model.kv_cache_dim is not None
                else model.attention_geometry(layer).head_dim
            )
            size = ceil(
                _union_size(heads) * 2 * dtype_bytes(model.kv_cache_dtype) * width
            )
            strides[device, (owner, replica)] += size
            row += size
        if available < row * config.block_size:
            raise ConfigurationError(
                f"device {device} cannot fit weights={allocated}, workspace={scratch[device]} and KV bytes per block={row*config.block_size} in {capacity} bytes"
            )
        result[device] = Budget(allocated, scratch[device], row, available)

    def capacity(device):
        budget = result[device]
        available = budget.available
        if config.kv_cache_memory_bytes is not None:
            if config.kv_cache_memory_bytes > available:
                raise ConfigurationError(
                    "Physical KV byte budget exceeds available KV memory"
                )
            available = config.kv_cache_memory_bytes
        pages = available // (budget.kv_per_token * config.block_size)
        if config.kv_cache_memory_bytes is not None and pages < 2:
            raise ConfigurationError(
                "Physical KV byte budget needs a null slot and usable slots"
            )
        return pages

    limits = {
        key: min(capacity(d) for d in devices) for key, devices in members.items()
    }
    return result, limits, strides


def _head_copies(totals, sources, targets, heads, per_head):
    """Copy each missing head from one replica and reuse local replicas."""
    local = local_kv_heads(heads, len(targets))
    replicas = max(1, len(sources) // heads)
    for i, target in enumerate(targets):
        begin = i * heads // len(targets)
        for head in range(begin, begin + local):
            start = head * len(sources) // heads
            if target in sources[start : start + replicas]:
                continue
            source = sources[start + i % replicas]
            totals[source, target] += per_head


def projection_transfers(model, layer, sources, targets, rows, element_bytes):
    """Q heads are sharded independently of the replicated K and V heads."""
    if sources == targets:
        return ()
    geometry = model.attention_geometry(layer)
    q, kv = projection_widths(model, geometry, 1)
    heads = geometry.num_key_value_heads
    if model.kv_cache_dim is not None or heads >= max(len(sources), len(targets)):
        total = ceil(rows * (q + geometry.kv_projections * kv) * element_bytes)
        return copies(sources, targets, total, src_sharded=True, dst_sharded=True)
    totals = defaultdict(int)
    query_bytes = ceil(rows * q * element_bytes)
    for copy in copies(
        sources, targets, query_bytes, src_sharded=True, dst_sharded=True
    ):
        totals[copy.source, copy.target] += copy.nbytes
    per_head = ceil(rows * (kv // heads) * geometry.kv_projections * element_bytes)
    _head_copies(totals, sources, targets, heads, per_head)
    return tuple(Copy(src, dst, size) for (src, dst), size in totals.items())


def activation_transfers(model, layer, source, target, producer, consumer, width, rows):
    """Resolve a single dependency with the same layouts for inspection and execution."""
    element_bytes = dtype_bytes(model.activation_dtype)
    if producer == "qkv_proj":
        return projection_transfers(model, layer, source, target, rows, element_bytes)
    if producer == "router":
        # One score and one expert index per selected route.
        entries = 1 if consumer == "routed_experts" else model.moe.num_experts_per_tok
        nbytes = rows * entries * 8
    else:
        nbytes = ceil(width * rows * element_bytes)
    return copies(
        source,
        target,
        nbytes,
        src_sharded=producer in SHARDED,
        dst_sharded=consumer in SHARDED_INPUTS,
    )
