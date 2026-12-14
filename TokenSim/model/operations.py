"""Ordered tensor dependencies for a model's target layers."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from math import prod

from TokenSim.config.model_config import ModelSpec


@dataclass(frozen=True, slots=True)
class Weight:
    """A logical tensor, scoped to the layer except for vocabulary weights."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    metadata: bool = False

    @property
    def elements(self) -> int:
        return prod(self.shape)


@dataclass(frozen=True, slots=True)
class KVAccess:
    """Cache geometry consumed and updated by this attention operation."""

    kind: str
    heads: int
    head_dim: int
    window: int
    dtype: str
    latent_width: int | None = None
    compress_ratio: int = 1


@dataclass(frozen=True, slots=True)
class Operation:
    """The name identifies the output tensor within one layer.

    Inputs refer to preceding outputs, or to the layer input. Width counts
    elements per output row before sharding. Routed work uses one row per
    selected expert. Fusion names describe eligible groups of operations.
    """

    name: str
    inputs: tuple[str, ...]
    width: int
    group: str | None = None
    weights: tuple[Weight, ...] = ()
    kv: KVAccess | None = None
    fusion: str | None = None
    # Fused preprocessing and its half-open input slice in the projection.
    preprocessing: tuple[tuple[str, int, int], ...] = ()

    @property
    def weight_elements(self) -> int:
        return sum(w.elements for w in self.weights if not w.metadata)


def _attention(model, layer):
    geometry = model.attention_geometry(layer.layer_id)
    hidden = model.hidden_size
    heads = model.num_attention_heads
    query = heads * geometry.head_dim
    dtype = model.operator_dtype("attention")
    latent = model.kv_cache_dim
    kv_heads = geometry.num_key_value_heads
    preprocessing = []
    if model.attention_type == "mla":
        dims = model.mla_dimensions
        latent = dims.cache_width
        kv_heads = 1
        value = heads * dims.v_head_dim
        projected = query + latent
        projection = (
            Weight("q_a", (dims.q_lora_rank, hidden), dtype),
            Weight("q_b", (query, dims.q_lora_rank), dtype),
            Weight("kv_a", (latent, hidden), dtype),
            Weight("q_norm", (dims.q_lora_rank,), dtype),
            Weight("kv_norm", (dims.kv_lora_rank,), dtype),
        )
        core = (
            Weight(
                "kv_b",
                (heads * (dims.nope_head_dim + dims.v_head_dim), dims.kv_lora_rank),
                dtype,
            ),
        )
        output = (Weight("o_proj", (hidden, value), dtype),)
    elif model.components:
        projected = query + geometry.head_dim
        value = query
        projection = core = output = ()
    else:
        kv_width = latent or kv_heads * geometry.head_dim
        projected = query + geometry.kv_projections * kv_width
        value = query
        projection = (Weight("qkv_proj", (projected, hidden), dtype),)
        if model.qk_norm:
            projection += (Weight("qk_norm", (2, geometry.head_dim), dtype),)
            preprocessing.extend(
                (("q_norm", 0, query), ("k_norm", query, query + kv_width))
            )
        if model.block_layout.value_norm:
            # For tied K/V the two consumers read the same projection.
            preprocessing.append(("value_norm", projected - kv_width, projected))
        preprocessing.append(("rope", 0, query + kv_width))
        core = ()
        output = (Weight("o_proj", (hidden, value), dtype),)

    cache = KVAccess(
        "latent" if model.attention_type == "mla" else layer.attention_kind,
        kv_heads,
        geometry.head_dim,
        model.attention_window(layer.layer_id),
        model.kv_cache_dtype,
        latent,
        layer.compress_ratio,
    )
    fused = "attention" if model.components else None
    yield Operation(
        "qkv_proj",
        ("attention_norm",),
        projected,
        "attention",
        projection,
        fusion=fused,
        preprocessing=tuple(preprocessing),
    )
    yield Operation(
        "attention_kernel", ("qkv_proj",), value, "attention", core, cache, fused
    )
    yield Operation(
        "o_proj", ("attention_kernel",), hidden, "attention", output, fusion=fused
    )


def _dense(model):
    hidden = model.hidden_size
    size = model.intermediate_size
    dtype = model.operator_dtype("dense_ffn")
    branches = ("gate_proj", "up_proj") if model.gated else ("up_proj",)
    for name in branches:
        yield Operation(
            name,
            ("ffn_norm",),
            size,
            "ffn",
            (Weight(name, (size, hidden), dtype),),
            fusion="gate_up" if model.gated else None,
        )
    yield Operation("activation", branches, size, "ffn")
    yield Operation(
        "down_proj",
        ("activation",),
        hidden,
        "ffn",
        (Weight("down_proj", (hidden, size), dtype),),
    )


def _experts(model):
    hidden = model.hidden_size
    moe = model.moe
    size = model.moe_intermediate_size
    yield Operation(
        "router",
        ("ffn_norm",),
        moe.num_experts,
        "ffn",
        (Weight("router", (moe.num_experts, hidden), model.operator_dtype("router")),),
    )
    outputs = ["router", "routed_experts"]
    for name, count in (
        ("routed_experts", moe.num_experts),
        ("shared_experts", moe.num_shared_experts),
    ):
        if not count:
            continue
        dtype = model.operator_dtype(name, model.operator_dtype(name.removesuffix("s")))
        routed = name == "routed_experts"
        if not routed:
            outputs.append(name)
        yield Operation(
            name,
            ("ffn_norm", "router") if routed else ("ffn_norm",),
            hidden,
            "ffn",
            (
                Weight(
                    name + ".up",
                    (count, model.ffn_projection_count * size, hidden),
                    dtype,
                ),
                Weight(name + ".down", (count, hidden, size), dtype),
            ),
            fusion="experts",
        )
    yield Operation("combine", tuple(outputs), hidden, "ffn", fusion="experts")


def _layer(model, layer):
    hidden = model.hidden_size
    layout = model.block_layout
    source = "input"
    if layer.layer_id == 0:
        source = "embedding"
        yield Operation(
            source,
            ("input",),
            hidden,
            weights=(
                Weight(
                    source, (model.vocab_size, hidden), model.operator_dtype(source)
                ),
            ),
        )
        if layout.embedding_scale:
            yield Operation("embedding_scale", (source,), hidden)
            source = "embedding_scale"
    yield Operation("attention_norm", (source,), hidden)
    yield from _attention(model, layer)
    attention = "o_proj"
    if layout.attention_output_norm:
        attention = "attention_output_norm"
        yield Operation(
            attention,
            ("o_proj",),
            hidden,
            weights=(Weight(attention, (hidden,), model.operator_dtype("norm")),),
        )
    yield Operation("attention_residual", (source, attention), hidden)
    yield Operation("ffn_norm", ("attention_residual",), hidden)
    if layer.moe_routing != "none":
        yield from _experts(model)
        ffn = "combine"
    else:
        yield from _dense(model)
        ffn = "down_proj"
    if layout.ffn_output_norm:
        yield Operation(
            "ffn_output_norm",
            (ffn,),
            hidden,
            weights=(
                Weight("ffn_output_norm", (hidden,), model.operator_dtype("norm")),
            ),
        )
        ffn = "ffn_output_norm"
    yield Operation("ffn_residual", ("attention_residual", ffn), hidden)
    output = "ffn_residual"
    if layout.layer_scale:
        yield Operation(
            "layer_scale",
            (output,),
            hidden,
            weights=(Weight("layer_scale", (1,), model.operator_dtype("norm")),),
        )
        output = "layer_scale"
    if layer.layer_id == model.num_layers - 1:
        yield Operation("final_norm", (output,), hidden)
        name = "embedding" if model.tie_word_embeddings else "lm_head"
        yield Operation(
            "lm_head",
            ("final_norm",),
            model.vocab_size,
            weights=(
                Weight(name, (model.vocab_size, hidden), model.operator_dtype(name)),
            ),
        )
        if layout.logit_softcap:
            yield Operation("logit_softcap", ("lm_head",), model.vocab_size)


def _packed_weights(model):
    """Associate the native target inventory with the consuming operation."""
    from TokenSim.config.weight_memory import packed_weight_memory

    groups = defaultdict(list)
    for tensor in packed_weight_memory(model, include_mtp=False)["tensors"]:
        name = tensor["name"]
        if name.startswith("layers."):
            _, index, name = name.split(".", 2)
            layer = int(index)
            role = {
                "attn_norm": "attention_norm",
                "ffn_norm": "ffn_norm",
                "hc_attn": "attention_residual",
                "hc_ffn": "ffn_residual",
                "ffn": "router",
                "experts": "routed_experts",
                "shared": "shared_experts",
            }.get(name.split(".")[0], "attention_kernel")
            if name.startswith(
                ("attn.fused_", "attn.wq_", "attn.q_norm", "attn.kv_norm")
            ):
                role = "qkv_proj"
            elif name.startswith("attn.wo_"):
                role = "o_proj"
        else:
            role = "final_norm" if name.startswith("hc_head.") else name
            layer = 0 if role == "embedding" else model.num_layers - 1
        groups[layer, role].append(
            Weight(
                name,
                tuple(tensor["shape"]),
                tensor["dtype"],
                bool(tensor["metadata_bytes"]),
            )
        )
    if model.tie_word_embeddings:
        groups[model.num_layers - 1, "lm_head"] = groups[0, "embedding"]
    return groups


def operations(model: ModelSpec) -> tuple[tuple[Operation, ...], ...]:
    """Share equivalent layer definitions, including local attention geometry."""
    templates = {}
    result = []
    packed = _packed_weights(model) if model.components else None
    for layer in model.layer_specs(include_mtp=False):
        index = layer.layer_id
        key = (
            index == 0,
            index == model.num_layers - 1,
            layer.attention_kind,
            layer.compress_ratio,
            layer.moe_routing,
            model.attention_geometry(index),
            model.attention_window(index),
        )
        if key not in templates:
            ops = tuple(_layer(model, layer))
            if packed is not None:
                ops = tuple(
                    replace(op, weights=tuple(packed[index, op.name])) for op in ops
                )
            templates[key] = ops
        result.append(templates[key])
    return tuple(result)
