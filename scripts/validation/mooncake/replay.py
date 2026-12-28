"""Check shared L3 accounting on a complete AgentX parent and child tree."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from .records import write_table

TRACE = "bbdcb12440a7ab3496b9fac8b5f9824b1672"
TREE_SHA256 = "62c660b825c155994474d1db5751000ccd58be02dfb309257aaf35765c045bd1"
FLAGS = """
--model deepseek-v4-pro-0813-dspark --batching paged-attn --block_size 256
--max_num_batched_tokens 8192 --operator_backend vllm --attention_backend module
--mhc_backend module --moe_backend deep_gemm_amxf4_mega_moe
--mtp_num_speculative_tokens 5 --mtp_acceptance_length 2.49 --dp_lockstep
--workload_type agentx_weka --agentx_concurrency 1 --agentx_profile_duration 1200
--no-agentx_warmup --random_seed 0 --verbose none
""".split()


def inputs(dataset, root):
    with dataset.open() as stream:
        tree = next((r for r in map(json.loads, stream) if r["id"] == TRACE), None)
    encoded = json.dumps(tree, sort_keys=True, separators=(",", ":"))
    if hashlib.sha256(encoded.encode()).hexdigest() != TREE_SHA256:
        raise ValueError(f"Missing or modified AgentX tree {TRACE}")
    root.mkdir(parents=True, exist_ok=True)
    (root / "tree.jsonl").write_text(encoded + "\n")
    (root / "arrivals.jsonl").write_text('{"time_s":0,"trace_index":0}\n')
    cluster = json.loads(Path("data/clusters/8_b200/dep8.json").read_text())
    group = cluster["worker_groups"][0]
    cluster["topology"] = "gb200_nvl72"
    cluster["networks"]["node1"] = cluster["networks"]["node0"]
    cluster["worker_groups"] = [
        dict(group, hardware="gb200", network=node, num_workers=4)
        for node in cluster["networks"]
    ]
    (root / "cluster.json").write_text(json.dumps(cluster, indent=2))


def cases():
    master = dict(mode="embedded", global_segment_size_gb=140, local_buffer_size_gb=4)
    direct = dict(
        **master,
        cache_layout="grouped",
        lookup_async=True,
        load_async=True,
        transfer_overlap=True,
    )
    yield "direct", "MooncakeStoreConnector", direct
    yield "mean", "MooncakeStoreConnector", dict(
        **direct, operation_profile="inferencex-gb200", profile_concurrency=1
    )
    tiered = dict(
        backend="mooncake",
        mooncake=master,
        transfer_utilization=1,
        l2_bytes_per_rank=128 << 20,
        staging_bytes_per_rank=32 << 20,
    )
    for policy in (
        "write_through",
        "write_around",
        "write_back",
        "selective_write_back",
        "affinity",
    ):
        yield policy, "TieredKVConnector", dict(
            **tiered, write_policy="write_back" if policy == "affinity" else policy
        )


def check(path):
    result = json.loads((path / "agentx_c1.json").read_text())
    (service,) = result["l3_services"]
    traffic = service["completed_bytes"]
    replay = path / "replay"
    with (replay / "requests.jsonl").open() as stream:
        requests = list(map(json.loads, stream))
    snapshot = json.loads((replay / "cache_windows.jsonl").read_text().splitlines()[-1])
    sources = ("gpu_hit_tokens", "cpu_hit_tokens", "computed_input_tokens")
    if (
        len(requests) != 21
        or result["termination_reason"] != "completed"
        or any(
            r["outcome"] != "successful"
            or sum(r[k] for k in sources) != r["input_tokens"]
            for r in requests
        )
        or sum(r["input_tokens"] for r in requests) != 818752
    ):
        raise ValueError(f"Incomplete request accounting in {path}")
    workers = snapshot["workers"]
    if (
        service["clients"] != 8
        or service["embedded"]["nodes"] != 2
        or any(service["pending_bytes"].values())
        or service["storage"]["pinned_pages"]
        or any(
            w["dma_pinned_slots"]
            or w["external_cache"]["write_jobs"]
            or w["external_cache"]["loading_requests"]
            for w in workers
        )
    ):
        raise ValueError(f"Invalid placement or undrained transfers in {path}")
    tails = [
        w["external_cache"]["tail"] for w in workers if "tail" in w["external_cache"]
    ]
    if any(t["completed_l3_write_bytes"] != traffic["write"] for t in tails):
        raise ValueError(f"Workers disagree on the final shared byte count in {path}")
    drain = max((t["completed_at"] - t["started_at"] for t in tails), default=0.0)
    network = service["embedded"]["network_bytes"]
    return dict(
        case=path.name,
        requests=len(requests),
        **{k: sum(r[k] for r in requests) for k in sources},
        l3_read_bytes=traffic["read"],
        l3_write_bytes=traffic["write"],
        network_bytes=sum(network.values()) if network is not None else None,
        drain_ms=round(drain * 1000, 6),
        l2_rejections=sum(
            w["external_cache"]["storage"].get("refused_l2_writes", 0) for w in workers
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.output
    inputs(args.dataset, root)
    rows = []
    for name, connector, options in cases():
        path = root / name
        path.mkdir(exist_ok=True)
        config = path / "store.json"
        config.write_text(
            json.dumps(
                dict(
                    kv_connector=connector,
                    kv_role="kv_both",
                    kv_connector_extra_config=options,
                ),
                indent=2,
            )
        )
        command = [
            sys.executable,
            "benchmark.py",
            *FLAGS,
            "--cluster",
            root / "cluster.json",
            "--dataset_path",
            root / "tree.jsonl",
            "--agentx_root_arrivals",
            root / "arrivals.jsonl",
            "--kv_transfer_config",
            config,
            "--router_policy",
            "consistent_hash" if name == "affinity" else "none",
            "--results_path",
            path,
        ]
        with (path / "run.log").open("w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        rows.append(check(path))
        print(name, "passed", flush=True)
    write_table(root / "replay.csv", rows)


if __name__ == "__main__":
    main()
