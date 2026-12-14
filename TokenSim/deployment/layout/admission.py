"""Resident KV accounting for fixed serving cohorts on compiled AF ranks."""

from dataclasses import dataclass, replace

from TokenSim.config.cache_config import stage_layer_range
from TokenSim.config.constants import _GB
from TokenSim.config.validation import integer
from TokenSim.deployment.layout.compressed import layer_residence
from TokenSim.deployment.layout.records import RankKey, ReplicaLayout
from TokenSim.errors import ConfigurationError, SimulationStateError


def rank_layer_kv_bytes(plan, binding, context):
    """Return bounded-window KV residence per layer on one physical rank."""
    integer(context, "KV context")
    if binding.kv_partition is None:
        return {}
    if plan.compressed_kv_layout is not None:
        return layer_residence(plan.compressed_kv_layout, context)
    domain = plan.domain_runtime(binding.domain)
    layers = tuple(
        stage_layer_range(
            plan.total_layers,
            domain.pipeline_parallel_size,
            binding.pp_rank,
            domain.pipeline_layer_counts,
        )
    )
    per_layer = binding.kv_partition.bytes_per_token // len(layers)
    return {
        layer: (
            binding.kv_partition.for_layer(layer).bytes_per_token
            if binding.kv_partition.layer_partitions
            else per_layer
        )
        * min(context, plan.layer_plan(layer).attention_window or context)
        for layer in layers
    }


def rank_kv_bytes(plan, binding, context):
    return sum(rank_layer_kv_bytes(plan, binding, context).values())


@dataclass(frozen=True)
class KVLease:
    request_id: int
    domain: str
    instance: str
    maximum_context: int
    current_context: int


class ResidentKV:
    """Validate peak cohort residence before launching model work.

    The cohort executor has no paging or preemption. Reservations are explicit
    byte leases on all required physical KV shards, including bounded windows.
    """

    def __init__(self, plan):
        self.plan = plan
        self.leases = {}
        self.reserved = {state.physical_identity: 0 for state in plan.physical_states}
        self.reserved_by_rank = {}

    def _rank_bytes(self, domain, instance, context):
        return {
            binding.rank_key: rank_kv_bytes(self.plan, binding, context)
            for binding in self.plan.bindings_for_instance(domain, instance)
        }

    def _bytes(self, domain, instance, context):
        result = {}
        for rank, size in self._rank_bytes(domain, instance, context).items():
            binding = self.plan.binding(*rank)
            result[binding.physical_identity] = (
                result.get(binding.physical_identity, 0) + size
            )
        return result

    def admit(self, request_id, domain, instance, *, maximum_context, current_context):
        integer(request_id, "request ID")
        integer(maximum_context, "maximum KV context", minimum=1)
        integer(current_context, "current KV context")
        if request_id in self.leases or current_context > maximum_context:
            raise ConfigurationError(
                "KV lease must have a unique request and bounded context"
            )
        sizes = self._bytes(domain, instance, maximum_context)
        rank_sizes = self._rank_bytes(domain, instance, maximum_context)
        replica = self.plan.replica_for_instance(domain, instance)
        for rank, blocks in replica.local_gpu_blocks:
            partition = self.plan.binding(*rank).kv_partition
            usable_blocks = blocks - int(self.plan.compressed_kv_layout is not None)
            budget = (
                max(0, usable_blocks) * partition.bytes_per_block if partition else 0
            )
            required = self.reserved_by_rank.get(rank, 0) + rank_sizes[rank]
            if required > budget:
                raise ConfigurationError(
                    f"resident KV exceeds compiled replica budget on {rank}: "
                    f"required_bytes={required}, available_bytes={budget}"
                )
        for physical, size in sizes.items():
            state = self.plan.physical_state(physical)
            required = (
                state.model_bytes
                + state.protocol_buffer_bytes
                + self.reserved[physical]
                + size
            )
            if self.plan.compressed_kv_layout is not None:
                required += self.plan.compressed_kv_layout.physical_slot_bytes
            if required > state.capacity_bytes:
                raise ConfigurationError(
                    f"resident KV does not fit on {physical}: required={required}, available={state.capacity_bytes}"
                )
        self.leases[request_id] = KVLease(
            request_id, domain, instance, maximum_context, current_context
        )
        for physical, size in sizes.items():
            self.reserved[physical] += size
        for rank, size in rank_sizes.items():
            self.reserved_by_rank[rank] = self.reserved_by_rank.get(rank, 0) + size

    def commit(self, request_id, context):
        integer(context, "committed KV context")
        lease = self.leases[request_id]
        if context > lease.maximum_context:
            raise SimulationStateError("KV commit exceeds the admitted reservation")
        self.leases[request_id] = replace(lease, current_context=context)

    def release(self, request_id):
        lease = self.leases.pop(request_id)
        for physical, size in self._bytes(
            lease.domain, lease.instance, lease.maximum_context
        ).items():
            self.reserved[physical] -= size
        for rank, size in self._rank_bytes(
            lease.domain, lease.instance, lease.maximum_context
        ).items():
            self.reserved_by_rank[rank] -= size

    def summary(self):
        current = {physical: 0 for physical in self.reserved}
        for lease in self.leases.values():
            for physical, size in self._bytes(
                lease.domain, lease.instance, lease.current_context
            ).items():
                current[physical] += size
        return {
            "requests": len(self.leases),
            "reserved_peak_kv_bytes": dict(self.reserved),
            "resident_current_kv_bytes": current,
        }


def compile_replicas(
    domain_configs,
    binding_by_key,
    physical_states,
    *,
    block_size,
    watermark,
    compressed_kv,
    kv_cache_capacity_tokens_per_dp_rank,
    kv_cache_capacity_tokens_total,
):
    """Bound each replica by its smallest physical rank capacity."""
    state_by_physical = {state.physical_identity: state for state in physical_states}
    replicas: list[ReplicaLayout] = []
    for domain in domain_configs:
        replica_capacity = kv_cache_capacity_tokens_per_dp_rank
        if (
            domain.capability == "af_attention"
            and kv_cache_capacity_tokens_total is not None
        ):
            replica_capacity = (
                kv_cache_capacity_tokens_total // domain.parallel.data_parallel_size
            )
            if replica_capacity < block_size:
                raise ConfigurationError(
                    "AF total capacity must allow at least one KV block per A replica"
                )
        for instance in domain.logical_instances:
            instance_bindings = tuple(
                sorted(
                    (
                        binding_by_key[(domain.name, mapping.domain_rank)]
                        for mapping in instance.rank_mapping
                    ),
                    key=lambda binding: binding.tp_rank,
                )
            )
            local_gpu: list[tuple[RankKey, int]] = []
            local_cpu: list[tuple[RankKey, int]] = []
            for binding in instance_bindings:
                if binding.kv_partition is None:
                    gpu_blocks = cpu_blocks = 0
                else:
                    state = state_by_physical[binding.physical_identity]
                    raw_gpu_blocks = (
                        state.capacity_bytes
                        - state.model_bytes
                        - state.protocol_buffer_bytes
                    ) // binding.kv_partition.bytes_per_block
                    gpu_blocks = max(
                        0, raw_gpu_blocks - int(watermark * raw_gpu_blocks)
                    )
                    if replica_capacity is not None:
                        gpu_blocks = min(
                            gpu_blocks,
                            replica_capacity // block_size,
                        )
                    cpu_blocks = int(
                        min(
                            32768,
                            32768 * _GB // binding.kv_partition.bytes_per_block,
                        )
                    )
                    if compressed_kv is not None:
                        cpu_blocks = 0
                local_gpu.append((binding.rank_key, gpu_blocks))
                local_cpu.append((binding.rank_key, cpu_blocks))
            leader = next(
                (
                    binding.rank_key
                    for binding in instance_bindings
                    if binding.is_scheduler_leader
                ),
                None,
            )
            replicas.append(
                ReplicaLayout(
                    domain=domain.name,
                    capability=domain.capability,
                    instance=instance.name,
                    dp_rank=instance_bindings[0].dp_rank,
                    rank_keys=tuple(binding.rank_key for binding in instance_bindings),
                    leader_rank_key=leader,
                    local_gpu_blocks=tuple(local_gpu),
                    local_cpu_blocks=tuple(local_cpu),
                    logical_gpu_blocks=(
                        min(value for _, value in local_gpu)
                        if domain.capability == "af_attention"
                        else 0
                    ),
                    logical_cpu_blocks=(
                        min(value for _, value in local_cpu)
                        if domain.capability == "af_attention"
                        else 0
                    ),
                )
            )
    return replicas
