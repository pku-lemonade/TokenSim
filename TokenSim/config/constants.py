_GB = 1 << 30

WORKER_ROLES = frozenset({"hybrid", "prefill", "decode"})
WORKER_ROLE_PREFIXES = {"hybrid": "h", "prefill": "p", "decode": "d"}
KV_TRANSFER_ROLES = frozenset({"kv_producer", "kv_consumer", "kv_both"})

WORKER_CAPABILITIES = frozenset(
    {"prefill", "decode_full", "af_attention", "af_ffn", "compute"}
)
WORKER_CAPABILITY_ORDER = (
    "prefill",
    "decode_full",
    "af_attention",
    "af_ffn",
    "compute",
)
LEGACY_ROLE_CAPABILITIES = {
    "prefill": frozenset({"prefill"}),
    "decode": frozenset({"decode_full"}),
    "hybrid": frozenset({"prefill", "decode_full"}),
}


# Candidate row tile sizes used by expert scheduling and workspace allocation.
BLOCK_MS = (16, 32, 64, 128, 192, 240)
