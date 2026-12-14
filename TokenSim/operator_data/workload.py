"""FLOP and byte accounting for the operators TokenSim schedules.

Every function returns an :class:`OperatorWork`. These formulas are the single
source of truth for the analytical estimators, the ``*_analysis`` tables, and
the documentation; see ``docs/reference/operator-latency.md``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Mapping

from TokenSim.dtypes import CAST_OPERATIONS, dtype_size_bytes
from TokenSim.hardware.device import dtype_bytes, normalize_dtype
from TokenSim.hardware.weight_storage import weight_storage_bytes
from TokenSim.operator_data.key_normalization import canonical_histogram

ACTIVATION_DTYPE_FOR_WEIGHT_ONLY = "fp16"


@dataclass(frozen=True)
class OperatorWork:
    flops: float
    weight_bytes: float = 0.0
    activation_bytes: float = 0.0
    kv_bytes: float = 0.0
    details: Mapping[str, Any] = field(default_factory=dict)

    @property
    def total_bytes(self) -> float:
        return self.weight_bytes + self.activation_bytes + self.kv_bytes

    @property
    def arithmetic_intensity(self) -> float:
        return self.flops / self.total_bytes if self.total_bytes > 0 else float("inf")


def activation_bytes_for(dtype: str) -> float:
    """Bytes per activation element given the storage dtype of the weights."""
    canonical = normalize_dtype(dtype)
    if canonical.endswith("_wo"):
        return dtype_bytes(ACTIVATION_DTYPE_FOR_WEIGHT_ONLY)
    if canonical in {"int4", "nvfp4", "mxfp4", "int4_a8"}:
        # 4-bit activations are not used for LLM inference; these formats pair
        # 4-bit weights with fp8 activations.
        return 1.0
    return dtype_bytes(canonical)


def gemm_work(m: int, n: int, k: int, dtype: str) -> OperatorWork:
    b_w = dtype_bytes(dtype)
    b_a = activation_bytes_for(dtype)
    return OperatorWork(
        flops=2.0 * m * n * k,
        weight_bytes=float(k) * n * b_w,
        activation_bytes=(float(m) * k + float(m) * n) * b_a,
        details={"m": m, "n": n, "k": k, "dtype": normalize_dtype(dtype)},
    )


def grouped_gemm_work(
    batch_size: int, m: int, n: int, k: int, dtype: str, out_dtype: str
) -> OperatorWork:
    return OperatorWork(
        flops=2.0 * batch_size * m * n * k,
        weight_bytes=float(batch_size) * n * k * dtype_bytes(dtype),
        activation_bytes=float(batch_size)
        * m
        * (k * activation_bytes_for(dtype) + n * dtype_bytes(out_dtype)),
        details={
            "batch_size": batch_size,
            "m": m,
            "n": n,
            "k": k,
            "dtype": normalize_dtype(dtype),
            "out_dtype": normalize_dtype(out_dtype),
        },
    )


def context_attention_work(
    batch_size: int,
    input_seq_len: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    attn_dtype: str,
    kv_cache_dtype: str,
    window_size: int = 0,
    causal: bool = True,
    context_len: int | None = None,
) -> OperatorWork:
    """Prefill attention core: QK^T, softmax, and PV for one padded batch.

    Softmax FLOPs are folded into the two matmuls (they are a small fraction
    and always fused). Causal masking halves the useful key range; a sliding
    window bounds the keys attended by each query.
    """
    h_q = num_heads * head_dim
    h_kv = num_kv_heads * head_dim
    b_a = dtype_bytes(attn_dtype)
    b_kv = dtype_bytes(kv_cache_dtype)
    keys_per_query = float(input_seq_len)
    if window_size and window_size > 0:
        keys_per_query = min(keys_per_query, float(window_size))
        causal_factor = 1.0 if window_size < input_seq_len else 0.5
    else:
        causal_factor = 0.5 if causal else 1.0
    flops = 4.0 * batch_size * input_seq_len * keys_per_query * h_q * causal_factor
    tokens = float(batch_size) * input_seq_len
    prefix = 0 if context_len is None else context_len - input_seq_len
    if prefix < 0:
        raise ValueError("attention context must cover every query token")
    if prefix:
        keys_per_query = prefix + (input_seq_len * 0.5 if causal else input_seq_len)
        if window_size:
            keys_per_query = min(keys_per_query, window_size)
        flops = 4.0 * batch_size * input_seq_len * keys_per_query * h_q
    cached_keys = prefix if not window_size else min(prefix, window_size)
    return OperatorWork(
        flops=flops,
        activation_bytes=tokens * 2 * h_q * b_a,  # read Q, write O
        kv_bytes=(tokens * 4 + batch_size * cached_keys * 2) * h_kv * b_kv,
        details={
            "batch_size": batch_size,
            "input_seq_len": input_seq_len,
            "keys_per_query": keys_per_query,
            "causal_factor": causal_factor,
        },
    )


def generation_attention_work(
    batch_size: int,
    context_len: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    attn_dtype: str,
    kv_cache_dtype: str,
    window_size: int = 0,
) -> OperatorWork:
    """Decode attention core: one query token per sequence against the KV cache."""
    h_q = num_heads * head_dim
    h_kv = num_kv_heads * head_dim
    b_a = dtype_bytes(attn_dtype)
    b_kv = dtype_bytes(kv_cache_dtype)
    keys = float(context_len)
    if window_size and window_size > 0:
        keys = min(keys, float(window_size))
    return OperatorWork(
        flops=4.0 * batch_size * keys * h_q,
        activation_bytes=float(batch_size) * 2 * h_q * b_a,
        kv_bytes=float(batch_size) * (2 * keys * h_kv * b_kv + 2 * h_kv * b_kv),
        details={"batch_size": batch_size, "context_len": context_len, "keys": keys},
    )


def ragged_generation_work(key):
    histogram = json.loads(
        canonical_histogram(key["context_lengths"], field="context_lengths")
    )
    batch = key["batch_size"]
    if type(batch) is not int or batch < 1:
        raise ValueError("ragged attention batch_size must be a positive integer")
    if (
        any(count != int(count) for _, count in histogram)
        or sum(count for _, count in histogram) != batch
    ):
        raise ValueError(
            "ragged attention histogram must contain exactly batch_size requests"
        )
    parts = [
        generation_attention_work(
            int(count),
            length,
            int(key["num_heads"]),
            int(key["num_kv_heads"]),
            int(key["head_dim"]),
            str(key["attn_dtype"]),
            str(key["kv_cache_dtype"]),
            int(key.get("window_size", 0)),
        )
        for length, count in histogram
    ]
    return OperatorWork(
        flops=sum(part.flops for part in parts),
        activation_bytes=sum(part.activation_bytes for part in parts),
        kv_bytes=sum(part.kv_bytes for part in parts),
        details={**key, "kernel_invocations": 1},
    )


def moe_work(
    num_tokens: int,
    hidden_size: int,
    inter_size: int,
    top_k: int,
    num_experts: int,
    tp_size: int,
    ep_size: int,
    dtype: str,
    gated: bool = True,
    imbalance: float = 1.0,
) -> OperatorWork:
    """Expert FFN work on one rank for ``num_tokens`` tokens entering the layer.

    ``imbalance`` scales the balanced per-rank routed load (1.0 = uniform);
    callers derive it from the routing histogram or the distribution label.
    """
    g = 2 if gated else 1
    b_w = dtype_bytes(dtype)
    b_a = activation_bytes_for(dtype)
    local_experts = max(1, -(-num_experts // ep_size))
    local_inter = max(1, -(-inter_size // tp_size))
    routed_pairs = float(num_tokens) * top_k
    local_pairs = routed_pairs / ep_size * imbalance
    active_local_experts = min(float(local_experts), max(1.0, local_pairs))
    flops = local_pairs * 2.0 * hidden_size * local_inter * (g + 1)
    weight_bytes = active_local_experts * (g + 1) * hidden_size * local_inter * b_w
    activation_bytes = local_pairs * (2 * hidden_size + (g + 1) * local_inter) * b_a
    return OperatorWork(
        flops=flops,
        weight_bytes=weight_bytes,
        activation_bytes=activation_bytes,
        details={
            "local_experts": local_experts,
            "local_inter": local_inter,
            "local_pairs": local_pairs,
            "active_local_experts": active_local_experts,
            "imbalance": imbalance,
        },
    )


_ELEMENTWISE_FLOPS_PER_ELEMENT = {
    "rmsnorm": 4.0,
    "post_attention_norm": 4.0,
    "layernorm": 5.0,
    "rope": 3.0,
    "residual_add": 1.0,
    "swiglu": 4.0,
    "gelu": 6.0,
    "geglu": 7.0,
    "scale": 1.0,
    "logit_softcap": 4.0,
    "data_reorder": 0.0,
    "other_residual": 1.0,
    "embedding_lookup": 0.0,
    "argmax": 1.0,
    "topk": 8.0,
    "weighted_combine": 2.0,
}

_ELEMENTWISE_BYTES_PER_ELEMENT = {
    # (reads + writes) expressed in element units of the token x hidden tensor
    "rmsnorm": 2.0,
    "post_attention_norm": 2.0,
    "layernorm": 2.0,
    "rope": 2.0,
    "residual_add": 3.0,
    "swiglu": 3.0,  # read gate and up, write one
    "gelu": 2.0,
    "geglu": 3.0,
    "scale": 2.0,
    "logit_softcap": 2.0,
    "data_reorder": 2.0,
    "other_residual": 2.0,
    "embedding_lookup": 2.0,
    "argmax": 1.0,
    "topk": 2.0,
    "weighted_combine": 3.0,
}


def elementwise_work(
    op_name: str, num_tokens: int, hidden_size: int, dtype: str
) -> OperatorWork:
    op = op_name.lower()
    if op in CAST_OPERATIONS:
        source, target = op.removeprefix("cast_").split("_to_")
        if normalize_dtype(dtype) != target:
            raise ValueError("cast table dtype must match its target dtype")
        elements = float(num_tokens) * hidden_size
        return OperatorWork(
            flops=elements,
            activation_bytes=elements
            * (dtype_size_bytes(source) + dtype_size_bytes(target)),
            details={"op_name": op, "source_dtype": source, "target_dtype": target},
        )
    if op not in _ELEMENTWISE_FLOPS_PER_ELEMENT:
        raise ValueError(f"unsupported elementwise op {op_name!r}")
    elements = float(num_tokens) * hidden_size
    b = activation_bytes_for(dtype)
    extra_bytes = (
        hidden_size * b
        if op in {"rmsnorm", "post_attention_norm", "layernorm"}
        else 0.0
    )  # weight vector
    return OperatorWork(
        flops=_ELEMENTWISE_FLOPS_PER_ELEMENT[op] * elements,
        activation_bytes=_ELEMENTWISE_BYTES_PER_ELEMENT[op] * elements * b
        + extra_bytes,
        details={"op_name": op, "num_tokens": num_tokens, "hidden_size": hidden_size},
    )


def work_for_table(
    table: str, key: Mapping[str, Any], *, gated: bool = True, imbalance: float = 1.0
) -> OperatorWork:
    """Dispatch a table query key to the matching work formula."""
    if table == "batched_gemm":
        base = gemm_work(int(key["m"]), int(key["n"]), int(key["k"]), str(key["dtype"]))
        g = int(key["groups"])
        return OperatorWork(
            base.flops * g,
            base.weight_bytes * g,
            base.activation_bytes * g,
            details=dict(key),
        )
    if table == "routed_experts":
        counts = json.loads(str(key["expert_tokens"]))
        h, i = int(key["hidden_size"]), int(key["inter_size"])
        tokens, experts = sum(counts), len(counts)
        b = (
            dtype_bytes(str(key["activation_dtype"]))
            if "activation_dtype" in key
            else activation_bytes_for(str(key["dtype"]))
        )
        projections = 3 if gated else 2
        dtype = str(key["dtype"])
        packed = normalize_dtype(dtype) in {"mxfp4", "mxfp4_wo"}
        payload, scales = 0, 0
        if packed:
            tensors = ((i, h),) * (projections - 1) + ((h, i),)
            for tensor in tensors:
                weights, metadata = weight_storage_bytes(tensor, dtype)
                payload += weights * experts
                scales += metadata * experts
        return OperatorWork(
            2.0 * projections * tokens * h * i + (4.0 if gated else 1.0) * tokens * i,
            (
                payload + scales
                if packed
                else float(projections) * experts * h * i * dtype_bytes(dtype)
            ),
            (2.0 * tokens * h + 2.0 * projections * tokens * i) * b,
            details={
                **key,
                **(
                    {
                        "weight_payload_bytes": payload,
                        "weight_scale_bytes": scales,
                        "dequant_elements": projections * experts * h * i,
                    }
                    if packed
                    else {}
                ),
            },
        )
    if table == "mla_attention":
        lengths = json.loads(str(key["context_lengths"]))
        b, heads = int(key["batch_size"]), int(key["num_heads"])
        rank, rope, value = (
            int(key["kv_lora_rank"]),
            int(key["rope_head_dim"]),
            int(key["v_head_dim"]),
        )
        # Histogram contains (context length, relative count); interpolation may vary batch only.
        mean_length = sum(length * weight for length, weight in lengths)
        query = int(key["query_len"])
        if (
            key["phase"] == "decode"
            and key["execution_mode"] == "absorbed"
            and query == 1
        ):
            flops = (
                2.0 * b * heads * mean_length * (2 * rank + rope)
                + 5.0 * b * heads * mean_length
            )
            cache_element_bytes = dtype_bytes(str(key["kv_cache_dtype"]))
            # Decode reads the existing latent+RoPE cache and appends the
            # current token once.  The write is intentionally separate from
            # the read length so a context of N does not silently price N+1
            # cache entries.
            cache_read = b * mean_length * (rank + rope) * cache_element_bytes
            cache_write = b * query * (rank + rope) * cache_element_bytes
            kv = cache_read + cache_write
            activation = (
                b * heads * (2 * rank + rope) * dtype_bytes(str(key["attn_dtype"]))
            )
        elif (
            key["phase"] == "prefill"
            and key["execution_mode"] == "expanded"
            and mean_length >= query
        ):
            cached = mean_length - query
            pairs = b * (query * cached + query * (query + 1) / 2)
            flops = (
                2.0 * heads * pairs * (int(key["nope_head_dim"]) + rope + value)
                + 5.0 * heads * pairs
            )
            cache_element_bytes = dtype_bytes(str(key["kv_cache_dtype"]))
            # Prefill writes one latent+RoPE entry per token; the expanded
            # head representation is produced transiently by the attention
            # kernel and is not the persisted cache layout.
            cache_read = b * cached * (rank + rope) * cache_element_bytes
            cache_write = b * query * (rank + rope) * cache_element_bytes
            kv = cache_read + cache_write
            activation = (
                b
                * query
                * heads
                * (int(key["nope_head_dim"]) + rope + value)
                * dtype_bytes(str(key["attn_dtype"]))
            )
        else:
            raise ValueError("Unsupported MLA phase/execution mode/query length")
        return OperatorWork(
            flops,
            activation_bytes=activation,
            kv_bytes=kv,
            details={
                **key,
                "cache_layout": "latent_plus_rope_replicated_per_A_TP_rank",
                "cache_read_bytes": locals().get("cache_read", 0.0),
                "cache_write_bytes": locals().get("cache_write", kv),
            },
        )
    if table == "gemm":
        return gemm_work(int(key["m"]), int(key["n"]), int(key["k"]), str(key["dtype"]))
    if table == "grouped_gemm":
        return grouped_gemm_work(
            int(key["batch_size"]),
            int(key["m"]),
            int(key["n"]),
            int(key["k"]),
            str(key["dtype"]),
            str(key["out_dtype"]),
        )
    if table == "context_attention":
        return context_attention_work(
            int(key["batch_size"]),
            int(key["input_seq_len"]),
            int(key["num_heads"]),
            int(key["num_kv_heads"]),
            int(key["head_dim"]),
            str(key["attn_dtype"]),
            str(key["kv_cache_dtype"]),
            int(key.get("window_size", 0)),
            context_len=int(key["context_len"]) if "context_len" in key else None,
        )
    if table == "ragged_generation_attention":
        return ragged_generation_work(key)
    if table == "generation_attention":
        return generation_attention_work(
            int(key["batch_size"]),
            int(key["context_len"]),
            int(key["num_heads"]),
            int(key["num_kv_heads"]),
            int(key["head_dim"]),
            str(key["attn_dtype"]),
            str(key["kv_cache_dtype"]),
            int(key.get("window_size", 0)),
        )
    if table == "moe":
        return moe_work(
            int(key["num_tokens"]),
            int(key["hidden_size"]),
            int(key["inter_size"]),
            int(key["top_k"]),
            int(key["num_experts"]),
            int(key["tp_size"]),
            int(key["ep_size"]),
            str(key["dtype"]),
            gated=gated,
            imbalance=imbalance,
        )
    if table == "elementwise":
        return elementwise_work(
            str(key["op_name"]),
            int(key["num_tokens"]),
            int(key["hidden_size"]),
            str(key["dtype"]),
        )
    raise ValueError(f"no work formula for table {table!r}")
