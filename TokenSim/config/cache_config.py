from __future__ import annotations

from typing import Any

from TokenSim.config.constants import _GB
from TokenSim.config.model_config import ModelSpec
from TokenSim.config.parallel_config import ParallelConfig, ParallelRankInfo
from TokenSim.errors import ConfigurationError
from TokenSim.hardware.device import DeviceSpec, dtype_bytes
from TokenSim.moe.placement import ExpertPlacement

# Host memory is modelled as a bounded swap space; see the note in __init__.
_HOST_SWAP_BYTES = 32768 * _GB


class CacheConfig:
    """Per-rank memory accounting: KV bytes per token and available KV blocks."""

    def __init__(
        self,
        block_size: int,
        device: DeviceSpec,
        model: ModelSpec,
        parallel_config: ParallelConfig | None = None,
        rank_info: ParallelRankInfo | None = None,
        expert_placement: ExpertPlacement | None = None,
        usable_memory_fraction: float = 1.0,
        kv_cache_capacity_tokens_per_dp_rank: int | None = None,
        max_num_batched_tokens: int = 8192,
        max_num_seqs: int = 64,
        speculative_tokens: int = 0,
        max_concurrent_batches: int = 2,
        moe_execution=None,
        attention_backend: str = "generic",
        runtime_memory_profile=None,
        runtime_memory_context=None,
        kv_cache_memory_bytes: int | None = None,
        placement_budget=None,
        pipeline_layer_counts=None,
        page_limit=None,
        workspace_bytes=0,
    ):
        self.block_size: int = block_size
        self.device = device
        self.model_spec = model
        self.model: str = model.model_id
        self.parallel_config = parallel_config or ParallelConfig.default()
        self.rank_info = rank_info or ParallelRankInfo()
        self.expert_placement = expert_placement
        self.moe_config = model.moe
        if runtime_memory_profile is not None and model.components is None:
            raise ConfigurationError(
                "runtime memory profiles currently require compressed attention"
            )
        if (
            model.components is not None
            and kv_cache_capacity_tokens_per_dp_rank is not None
        ):
            raise ConfigurationError(
                "compressed transformer cache capacity must be calculated from hardware and model, not overridden"
            )

        self.total_num_layers = model.num_layers
        self._layer_ids = stage_layer_range(
            model.num_layers,
            self.parallel_config.pipeline_parallel_size,
            self.rank_info.pp_rank,
            pipeline_layer_counts,
        )
        self.num_layers_per_rank = len(self._layer_ids)
        self.num_kv_heads = model.num_key_value_heads
        self.local_kv_heads = local_kv_heads(
            self.num_kv_heads,
            self.parallel_config.tensor_parallel_size,
        )
        self.head_dim = model.head_dim
        kv_bytes = dtype_bytes(model.kv_cache_dtype)
        self.size_per_token_unsharded = int(
            model.kv_elements_per_token() * kv_bytes * model.num_layers
        )
        if model.attention_geometries:
            self.size_per_token_unsharded = int(
                sum(
                    2 * geometry.num_key_value_heads * geometry.head_dim * kv_bytes
                    for geometry in model.attention_geometries
                )
            )
            self.size_per_token = int(
                sum(
                    2
                    * local_kv_heads(
                        model.attention_geometry(layer).num_key_value_heads,
                        self.parallel_config.tensor_parallel_size,
                    )
                    * model.attention_geometry(layer).head_dim
                    * kv_bytes
                    for layer in self._layer_ids
                )
            )
        elif model.attention_type == "mla":
            model.validate_mla_tp(self.parallel_config.tensor_parallel_size)
            self.local_kv_heads = 1
            self.size_per_token = int(
                model.kv_dim * kv_bytes * self.num_layers_per_rank
            )
        elif model.kv_cache_dim is not None:
            if model.kv_dim % self.parallel_config.tensor_parallel_size != 0:
                raise ConfigurationError(
                    f"model {model.model_id!r}: kv_cache_dim must be divisible by "
                    f"tensor_parallel_size {self.parallel_config.tensor_parallel_size}"
                )
            local_kv_dim = model.kv_dim // self.parallel_config.tensor_parallel_size
            self.size_per_token = int(
                local_kv_dim * 2 * kv_bytes * self.num_layers_per_rank
            )
        else:
            self.size_per_token = int(
                self.local_kv_heads
                * self.head_dim
                * 2
                * kv_bytes
                * self.num_layers_per_rank
            )

        self.weight_memory_report = None
        self.hybrid_layout = None
        self.memory_budget = None
        if model.components is not None:
            from TokenSim.config.moe_execution import MoEExecutionConfig
            from TokenSim.config.weight_memory import packed_weight_memory

            execution = MoEExecutionConfig.for_compressed_memory(
                self.parallel_config, moe_execution
            )
            self.weight_memory_report = packed_weight_memory(
                model,
                self.parallel_config,
                self.rank_info,
                self.expert_placement,
                include_mtp=speculative_tokens > 0,
                layout_backend=execution.weight_layout,
            )
            self.model_param_size_unsharded = packed_weight_memory(
                model, include_mtp=speculative_tokens > 0
            )["total_bytes"]
            self.model_param_size = self.weight_memory_report["total_bytes"]
            from TokenSim.block.hybrid.kv_layout import hybrid_kv_layout
            from TokenSim.block.hybrid.memory_budget import hybrid_memory_budget

            self.hybrid_layout = hybrid_kv_layout(
                model,
                block_size=block_size,
                max_num_batched_tokens=max_num_batched_tokens,
                max_concurrent_batches=max_concurrent_batches,
                speculative_tokens=speculative_tokens,
                include_mtp=speculative_tokens > 0,
            )
            self.memory_budget = hybrid_memory_budget(
                model,
                device,
                self.model_param_size,
                self.parallel_config,
                utilization=usable_memory_fraction,
                max_num_batched_tokens=max_num_batched_tokens,
                max_num_seqs=max_num_seqs,
                speculative_tokens=speculative_tokens,
                moe_execution=moe_execution,
                attention_backend=attention_backend,
                require_positive=runtime_memory_profile is None,
            )
            from TokenSim.config.runtime_memory import (
                RuntimeMemoryProfile,
                runtime_memory_identity,
            )

            binding = runtime_memory_identity(
                model,
                device,
                self.parallel_config,
                block_size=block_size,
                utilization=usable_memory_fraction,
                max_num_batched_tokens=max_num_batched_tokens,
                max_num_seqs=max_num_seqs,
                speculative_tokens=speculative_tokens,
                max_concurrent_batches=max_concurrent_batches,
                moe_execution=moe_execution,
                attention_backend=attention_backend,
                execution=runtime_memory_context,
            )
            self.memory_budget["deployment_identity"] = binding
            if runtime_memory_profile is not None:
                self.memory_budget = RuntimeMemoryProfile.from_value(
                    runtime_memory_profile
                ).apply(
                    self.memory_budget,
                    binding,
                    self.rank_info.global_rank,
                    self.parallel_config.world_size,
                )
        else:
            weight_bytes = dtype_bytes(model.dtype)
            self.model_param_size_unsharded = model.total_params() * weight_bytes
            self.model_param_size = self._rank_params() * weight_bytes
            # Block output norms and the layer scalar are replicated across TP.
            self.model_param_size += (
                self.num_layers_per_rank
                * model.block_layout.parameter_elements(model.hidden_size)
                * (1 - 1 / self.parallel_config.tensor_parallel_size)
                * weight_bytes
            )
            if model.attention_type == "mla":
                tp = self.parallel_config.tensor_parallel_size
                replicated = model.mla_dimensions.weight_elements(0, model.hidden_size)
                self.model_param_size += (
                    self.num_layers_per_rank * replicated * (1 - 1 / tp) * weight_bytes
                )

        if placement_budget is not None:
            self.model_param_size = placement_budget.weights
            self.size_per_token = placement_budget.kv_per_token
            self.reserved_bytes = (
                device.memory_reserved_bytes.value + placement_budget.workspace
            )
        else:
            self.reserved_bytes = device.memory_reserved_bytes.value
        if self.hybrid_layout is not None:
            self.physical_slot_bytes = self.hybrid_layout.physical_slot_bytes
            self.num_gpu_blocks = (
                self.memory_budget["available_kv_bytes"] // self.physical_slot_bytes
            )
            if runtime_memory_profile is not None and self.num_gpu_blocks == 0:
                raise ConfigurationError(
                    "observed runtime memory cannot hold one physical KV slot"
                )
            # This storage-equivalent value only supports legacy byte-reporting
            # interfaces. Allocation uses group slots and physical_slot_bytes.
            self.size_per_token = self.physical_slot_bytes // self.block_size
            self.size_per_token_unsharded = self.size_per_token
            self.num_cpu_blocks = 0
            self.usable_memory_bytes = self.memory_budget["hardware_budget_bytes"]
        else:
            # Preserve the generic model's existing runtime-reserve convention.
            capacity = (
                max(0.0, device.memory_capacity_bytes.value - self.reserved_bytes)
                * usable_memory_fraction
            )
            if placement_budget is not None:
                capacity = placement_budget.weights + placement_budget.available
            else:
                capacity -= workspace_bytes
            self.usable_memory_bytes = capacity
            if capacity <= self.model_param_size:
                raise ConfigurationError(
                    f"model {model.model_id!r} does not fit on device {device.device_id!r}: "
                    + f"model_param_size={self.model_param_size:.3e}, usable_memory={capacity:.3e} "
                    + f"(capacity={device.memory_capacity_bytes.value:.3e}, reserved={self.reserved_bytes:.3e})"
                )
            # Host swap remains bounded; native offload has a separate budget.
            self.num_cpu_blocks = int(
                min(32768, _HOST_SWAP_BYTES / self.size_per_token // self.block_size)
                if self.size_per_token
                else 0
            )
            self.num_gpu_blocks = int(
                (capacity - self.model_param_size)
                / self.size_per_token
                // self.block_size
                if self.size_per_token
                else 0
            )
            self.physical_slot_bytes = int(self.size_per_token * self.block_size)
            if page_limit is not None:
                # The owner may have a smaller remote shard. A compute-only
                # stage has no local KV stride and follows its logical owner.
                self.num_gpu_blocks = (
                    min(self.num_gpu_blocks, page_limit)
                    if self.physical_slot_bytes
                    else page_limit
                )
        if kv_cache_capacity_tokens_per_dp_rank is not None:
            if kv_cache_capacity_tokens_per_dp_rank <= 0:
                raise ConfigurationError("KV cache capacity override must be positive")
            if (
                kv_cache_capacity_tokens_per_dp_rank
                > self.num_gpu_blocks * self.block_size
            ):
                raise ConfigurationError("KV capacity exceeds physical page limit")
            self.num_gpu_blocks = (
                kv_cache_capacity_tokens_per_dp_rank // self.block_size
            )

        if kv_cache_memory_bytes is not None and self.physical_slot_bytes:
            from TokenSim.config.validation import integer

            integer(kv_cache_memory_bytes, "physical KV byte budget", minimum=1)
            if (
                runtime_memory_profile is not None
                or kv_cache_capacity_tokens_per_dp_rank is not None
            ):
                raise ConfigurationError(
                    "Choose one KV capacity source: bytes, tokens or runtime observation"
                )
            available = self.num_gpu_blocks * self.physical_slot_bytes
            if kv_cache_memory_bytes > available:
                raise ConfigurationError(
                    "Physical KV byte budget exceeds available KV memory"
                )
            slots = kv_cache_memory_bytes // self.physical_slot_bytes
            if slots < 2:
                raise ConfigurationError(
                    "Physical KV byte budget needs a null slot and usable slots"
                )
            self.num_gpu_blocks = slots
            if self.memory_budget is not None:
                self.memory_budget = dict(self.memory_budget)
                self.memory_budget["explicit_kv_budget_bytes"] = kv_cache_memory_bytes
                self.memory_budget["available_kv_bytes"] = (
                    slots * self.physical_slot_bytes
                )

    # -- parameter sharding ----------------------------------------------------

    def _rank_params(self) -> float:
        model = self.model_spec
        tp = self.parallel_config.tensor_parallel_size
        pp = self.parallel_config.pipeline_parallel_size
        if not model.is_moe or self.expert_placement is None:
            block_elements = model.block_layout.parameter_elements(model.hidden_size)
            return (model.total_params() - model.num_layers * block_elements) / (
                tp * pp
            ) + self.num_layers_per_rank * block_elements / tp
        owned_moe_layers = len(
            self.expert_placement.moe_layers_for_pp_rank(self.rank_info.pp_rank)
        )
        dense_layers = max(0, self.num_layers_per_rank - owned_moe_layers)
        sharded = sum(
            model.attention_params_per_layer(layer) for layer in self._layer_ids
        )
        sharded += self.num_layers_per_rank * model.block_layout.parameter_elements(
            model.hidden_size
        )
        sharded += dense_layers * model.dense_ffn_params_per_layer()
        sharded += model.embedding_params() / pp
        # The router is replicated. Shared experts are too when MoE layers
        # shard tokens over TP ranks (sequence parallel); otherwise they are
        # TP-sharded like a dense FFN.
        whole = owned_moe_layers * model.hidden_size * model.moe.num_experts
        shared = owned_moe_layers * model.moe.num_shared_experts * model.expert_params()
        if self.parallel_config.sequence_parallel_moe(False):
            whole += shared
        else:
            sharded += shared
        # Expert parallelism places whole experts on each rank; without it the
        # single placement group holds every expert as TP shards.
        experts = len(self.expert_placement.experts_for_rank(self.rank_info))
        experts *= owned_moe_layers * model.expert_params()
        if self.parallel_config.enable_expert_parallel:
            whole += experts
        else:
            sharded += experts
        return sharded / tp + whole

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_size": self.block_size,
            "size_per_token": self.size_per_token,
            "num_gpu_blocks": self.num_gpu_blocks,
            "num_cpu_blocks": self.num_cpu_blocks,
            "model_param_size": self.model_param_size,
            "reserved_bytes": self.reserved_bytes,
            "usable_memory_bytes": self.usable_memory_bytes,
            "local_kv_heads": self.local_kv_heads,
            "num_layers_per_rank": self.num_layers_per_rank,
            "weight_memory": self.weight_memory_report,
            "kv_layout": (
                self.hybrid_layout.to_dict()
                if self.model_spec.components
                else "uniform"
            ),
            "physical_slot_bytes": self.physical_slot_bytes,
            "memory_budget": self.memory_budget,
            "logged_equivalent_tokens_computed": (
                self.hybrid_layout.equivalent_tokens(self.num_gpu_blocks)
                if self.hybrid_layout
                else None
            ),
        }


def stage_layer_count(total_layers: int, pp_size: int, pp_rank: int) -> int:
    base = total_layers // pp_size
    remainder = total_layers % pp_size
    return base + (1 if pp_rank < remainder else 0)


def stage_layer_range(
    total_layers: int, pp_size: int, pp_rank: int, layer_counts=None
) -> range:
    if not 1 <= pp_size <= total_layers or not 0 <= pp_rank < pp_size:
        raise ConfigurationError("pipeline stage must own at least one model layer")
    if layer_counts is not None:
        if (
            len(layer_counts) != pp_size
            or any(type(count) is not int or count < 1 for count in layer_counts)
            or sum(layer_counts) != total_layers
        ):
            raise ConfigurationError(
                "pipeline_layer_counts must assign every model layer once to nonempty stages"
            )
        start = sum(layer_counts[:pp_rank])
        return range(start, start + layer_counts[pp_rank])
    start = pp_rank * (total_layers // pp_size) + min(pp_rank, total_layers % pp_size)
    return range(start, start + stage_layer_count(total_layers, pp_size, pp_rank))


def num_kv_heads(model: ModelSpec) -> int:
    return int(model.num_key_value_heads)


def local_kv_heads(kv_heads: int, tensor_parallel_size: int) -> int:
    """KV heads held by one TP rank; heads are replicated when kv_heads < tp."""
    if tensor_parallel_size <= kv_heads:
        if kv_heads % tensor_parallel_size != 0:
            raise ConfigurationError(
                f"KV heads {kv_heads} are not divisible by tensor_parallel_size "
                + f"{tensor_parallel_size}"
            )
        return kv_heads // tensor_parallel_size
    if tensor_parallel_size % kv_heads != 0:
        raise ConfigurationError(
            f"tensor_parallel_size {tensor_parallel_size} must be a multiple of KV heads "
            + f"{kv_heads} when replicating KV heads"
        )
    return 1
