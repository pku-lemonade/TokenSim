"""Deterministic CLI inputs for architecture comparisons, with no external datasets."""

import json
from pathlib import Path


def _json(path):
    return json.loads(path.read_text())


def _storage(root, directory, name):
    hbf = name != "store"
    # Match the eviction-and-restore case in tests/test_hbf.py.
    cluster = _json(root / "data/clusters/1_a100/h1.json")
    cluster["worker_groups"][0]["hardware"] = "h100_sxm"
    cluster["kv_cache_capacity_tokens_total"] = 80
    preset = "mooncake_store_hbf" if hbf else "mooncake_store_embedded"
    kv = _json(root / f"data/kv_transfer/{preset}.json")
    settings = kv["kv_connector_extra_config"]
    if hbf:
        settings["memory_capacity_blocks"] = 0
        settings["offload"]["config"]["capacity_bytes"] = 64 << 20
    if name == "async":
        kv["kv_connector"] = "UniformAsyncStore"
        settings.update(load_async=True, transfer_overlap=True)
    hashes = [[1, 2, 3, 4], [5, 6, 7, 8], [1, 2, 3, 4]]
    records = [[64, 2, {"hash_ids": ids}] for ids in hashes]
    for path, obj in (("cluster", cluster), ("kv", kv), ("requests", records)):
        (directory / f"{path}.json").write_text(json.dumps(obj))
    return dict(
        cluster="cluster.json",
        kv_transfer_config="kv.json",
        dataset_path="requests.json",
        workload_type="json_pairs",
        request_count=len(records),
        distribution="uniform",
        qps=1,
    )


def _cases(root):
    agent = dict(
        workload_type="agentx_weka",
        dataset_path=root / "tests/fixtures/agentx_weka.jsonl",
        agentx_concurrency=2,
        block_size=64,
        agentx_profile_duration=6,
        agentx_warmup_requests_per_lane=2,
        sticky_sessions=True,
    )
    return {
        "colocated": dict(
            prefill_range_len=16,
            decode_range_len=2,
            max_num_batched_tokens=48,
        ),
        "parallel": dict(cluster=root / "data/clusters/8_a100/tp2_pp2_dp2.json"),
        "pd": dict(
            cluster=root / "data/clusters/8_a100/p2d5.json",
            kv_transfer_config=root / "data/kv_transfer/mooncake_p2p.json",
        ),
        "af": dict(
            cluster=root / "data/clusters/af/decode_half_duplex.json",
            model="llama-3-8b",
            latency_backend="operator_table",
            latency_fallback="analytical_only",
            request_count=3,
        ),
        "moe": dict(
            cluster=root / "data/clusters/8_a100/moe_tp2_dp4.json",
            model="moe-toy",
            dp_lockstep=True,
            moe_routing_distribution="hot",
            moe_hot_experts="0,1",
            moe_hot_expert_fraction=0.8,
            request_count=3,
        ),
        "agentx": agent,
        "endpoint": dict(
            cluster=root / "data/clusters/8_a100/p2d5.json",
            kv_transfer_config="kv.json",
        ),
        "cutoff": dict(
            agent,
            sim_time=0.020,
            agentx_warmup=False,
            cluster=root / "data/clusters/8_a100/p2d5.json",
            kv_transfer_config="kv.json",
        ),
        "async": {},
        "hbf": {},
        "store": {},
        "operators": dict(
            cluster=root / "data/clusters/8_h100/tp8.json",
            model="llama-3-8b",
            latency_backend="operator_table",
            operator_backend="vllm",
            request_count=2,
        ),
        "compressed": dict(
            cluster=root / "data/clusters/8_b200/dep8.json",
            model="deepseek-v4-pro",
            latency_backend="operator_table",
            operator_backend="vllm",
            attention_backend="module",
            moe_backend="deep_gemm_amxf4_mega_moe",
            mhc_backend="module",
            mtp_num_speculative_tokens=3,
            dp_lockstep=True,
            mtp_acceptance_length=2.49,
            block_size=256,
            request_count=2,
        ),
        "trace": dict(request_count=2, trace_mode="full"),
        **{
            f"memory{n}": dict(
                request_count=n,
                distribution="uniform",
                qps=5,
                max_num_seqs=1,
                prefill_mean_len=16,
                decode_mean_len=2,
                kv_cache_memory_bytes=64 << 20,
            )
            for n in (32, 512, 5000)
        },
    }


CASES = tuple(_cases(Path()))
DEFAULT_CASES = tuple(name for name in CASES if name != "memory5000")


def arguments(name, root, directory, trace):
    options = dict(
        random_seed=23,
        verbose="none",
        results_path="results",
        cluster=root / "data/clusters/1_a100/h1.json",
        model="llama-7b",
        latency_backend="analytical",
        batching="paged-attn",
        block_size=16,
        distribution="burst",
        request_count=5,
        prefill_mean_len=32,
        prefill_range_len=0,
        decode_mean_len=4,
        decode_range_len=0,
        trace_mode="full" if trace and not name.startswith("memory") else "off",
    )
    options.update(_cases(root)[name])
    if name in {"hbf", "store", "async"}:
        options.update(_storage(root, directory, name))
    if name in {"endpoint", "cutoff"}:
        limits = {
            "send_bytes_per_second": 1_000_000_000,
            "receive_bytes_per_second": 1_000_000_000,
            "fabric_bytes_per_second": 2_000_000_000,
        }
        kv = dict(
            kv_connector="NoopConnector",
            kv_connector_extra_config={"pd_endpoint_limits": limits},
        )
        (directory / "kv.json").write_text(json.dumps(kv))
    flags = []
    for key, value in options.items():
        if isinstance(value, bool):
            flags.append(f"--{key}" if value else f"--no-{key}")
        else:
            flags.extend((f"--{key}", str(value)))
    return flags
