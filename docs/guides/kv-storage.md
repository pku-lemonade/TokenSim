# KV caching, transfer and storage

TokenSim models local prefix reuse, programmable cache control, prefill-to-decode KV transfer and external memory or flash tiers.

## Local prefix caching

With `--batching paged-attn`, requests reuse cached attention key/value (KV) blocks when they supply matching `hash_ids` for full input blocks.

```bash
tokensim \
  --batching paged-attn \
  --block_size 16 \
  --request_count 3 \
  --workload_type qwen_jsonl \
  --dataset_path ./dataset/prefix_reuse_example.jsonl \
  --cluster ./data/clusters/1_a100/h1.json \
  --model ./data/models/llama-7b.yaml \
  --qps 10 \
  --verbose none
```

A `qwen_jsonl` record supplies block hashes and optional namespace fields directly; a `json_pairs` record places them in its third element `[input_length, output_length, metadata]`.

```json
{
  "request_id": 1,
  "input_length": 48,
  "output_length": 4,
  "hash_ids": ["a", "b", "x"],
  "cache_salt": "optional-version",
  "reuse_group": "tenant-a"
}
```

Supply at least `floor(input_length / block_size)` entries in `hash_ids` to cover all full prompt blocks.
Lookup matches `(model, cache_salt, reuse_group)` and ordered block hashes starting from block 0, stopping at the earliest mismatch.
Even when every prompt block hits, the worker computes the final prompt token to sample the initial output token.
Released blocks retain their cached hashes until evicted in least-recently-used (LRU) order after uncached free blocks are exhausted.
Uniform caches publish prompt blocks once prompt processing finishes, and `output_hash_ids` publishes complete generated decode blocks when the prompt is block-aligned.
Grouped KV caches store multiple page granularities (such as full, sliding-window and compressed-attention groups) and reuse the longest prefix resident across every required group.

Result JSON files report `reuse_hit_blocks`, `reuse_miss_blocks`, `reuse_hit_tokens`, `effective_prefill_tokens` and `prefix_cache_hit_rate`.
These fields describe the initial prefill admission.
Decode admission and later recomputation preserve the original counters.
During recovery the cache publishes each full page after its final row completes.
The executor copies any missing prefix rows to the decode layout before resuming attention.
A recovering decode request keeps its decode phase in the trace.
The event details identify recovering requests in `recompute_request_ids` and all context builders in `context_build_request_ids`.
When one scheduler owns two KV layouts, it can reuse a prompt page on the decode ranks after its copy completes.
A page generated only in the decode layout stays out of the prefill index until prefill computes a compatible copy.

## Programmable cache policies

Select a cache-control policy with `--cache_policy`:

- `apc` or `noop`: standard automatic prefix caching.
- `retain`: priority- and deadline-based retention (`--cache_retention_priority`, `--cache_retention_seconds`).
- `quota`: session-level GPU slot reservation across active, loading and waiting requests (`--cache_quota_fraction`, `--cache_quota_max_wait_seconds`).
- `movement`: idle-gap demotion and pre-arrival restoration over an asynchronous store (`--cache_prefetch_lead_seconds`, `--cache_prefetch_budget_bytes`).
- `retain_movement`, `all`, `forced_movement`, `enhanced_coop`: composed retention, quota and movement policies.

`all` and `enhanced_coop` gate demotion on 80% physical GPU occupancy and a 0.5-second idle gap; `forced_movement` uses a 30-second window.
`enhanced_coop` estimates effective pause windows from observed admission and queue service, and supports `cache_one_shot=true` metadata to bypass external writes and reclaim unreferenced ephemeral child pages.
Set `--kv_cache_memory_bytes` to cap per-rank physical KV memory on ordinary workers, or use `--kv_cache_capacity_tokens_per_dp_rank` or `--runtime_memory_profile` (see [Workloads](workloads.md#observed-runtime-kv-capacity)).

## Select a KV connector

Pass a connector file via `--kv_transfer_config` or set `kv_transfer` on the cluster or worker group.
Explicit worker-group `kv_transfer` blocks take precedence over `--kv_transfer_config`, which overrides the cluster default.

For uniform paged KV, the prefill-to-decode transfer charges the valid tokens missing at the receiver.
The receiver pins reusable pages and reserves space for the sampled token before the copy.
A 17-token prompt with one resident 16-token page transfers one token of KV.
The `transfer_start` record in `pd_transport.lifecycle` reports `receiver_reused_pages` and `transferred_tokens`.
With a topology-based transfer, each completed flow also reports its ready time and physical resource IDs.
Blocking P2P and Mooncake connectors wait for receiver capacity and check the resident prefix when they reserve the pages.
A source page that contributes data stays pinned through the copy, including the time needed to acknowledge an in-flight cancellation.

Uniform paged caches retain logical page capacity for the full context.
Each sliding-window layer transfers only the missing rows in its current window.
For example, a 1,024-token window at position 2,048 covers positions 1,024 through 2,047.
Reusing that prefix at position 1,536 can require copying the earlier positions 512 through 1,023.
Grouped compressed caches account for physical slots according to their page layout.

| Connector | Role | Layout and media | Timing model |
| --- | --- | --- | --- |
| `NoopConnector` (default), `P2PConnector` | Prefill-to-decode handoff | Live request pages | Topology link or configured endpoint fabric (see [Worker layouts](serving.md)) |
| `MooncakeConnector` | Direct prefill-to-decode handoff | Live request blocks | Blocking protocol latency (`1.5x` fixed latency across nodes) |
| `MooncakeStoreConnector` | Shared remote or embedded prefix store | Uniform (DRAM + optional SSD/plugin) or grouped (DRAM) | Uniform charges step-blocking I/O; grouped queues overlap compute |
| `UniformAsyncStore` | Queued external store for uniform KV (PP1) | Uniform DRAM, SSD or storage plugin | Queued restoration, read priority and rate-limited background writes |
| `SimpleCPUOffloadConnector` | Per-rank host DRAM offload | Grouped pages in host DRAM | Queued per-worker host DMA |
| `TieredKVConnector` | L1 GPU + per-rank L2 DRAM + shared L3 store | Grouped pages across DRAM/SSD tiers | Queued DMA, shared network and L3 media service |
| `MultiConnector` | Composed connectors (`connectors` list) | Compatible uniform connectors | Longest-prefix load winner; summed load/save costs |

Top-level connector fields are `kv_connector`, `kv_role` (`kv_producer`, `kv_consumer` or `kv_both`, inferred from worker role when omitted), `kv_connector_extra_config`, `kv_rank` and `engine_id`.

```bash
tokensim \
  --batching paged-attn \
  --block_size 16 \
  --request_count 4 \
  --cluster ./data/clusters/1_a100/h1.json \
  --kv_transfer_config ./data/kv_transfer/mooncake_store_standalone_ssd.json \
  --dataset_path ./dataset/mooncake_reuse.json \
  --workload_type json_pairs \
  --model ./data/models/llama-7b.yaml \
  --qps 50 \
  --verbose none
```

## Mooncake store and transfer timing

Engines with the same `master_server_address` share one store instance in the simulation environment.
Store keys bind the model geometry, page byte layout, tensor/pipeline partition, `tenant_id`, `cache_prefix`, `group_id`, `pcp_rank`, `dcp_rank`, `cache_salt`, `reuse_group` and prefix hash sequence.

| Option in `kv_connector_extra_config` | Default | Behavior |
| --- | --- | --- |
| `cache_layout` | `uniform` | `uniform` or `grouped`, matched to the worker's KV layout |
| `page_format` | `slot` | Grouped Mooncake charges the physical GPU slot per key by default and the unpadded group size with `compact`. |
| `mode` | `embedded` | `embedded` (rank DRAM) or `standalone-store` (host link plus network hop) |
| `allocation_strategy` | `random` | Grouped embedded segments support random placement and `local_first`. |
| `protocol` | `rdma` | `tcp` (40 us, 12.5 GiB/s), `rdma` (8 us, 50 GiB/s), `nvlink` (2 us, 300 GiB/s) or `nvmeof` (80 us, 7 GiB/s) |
| `global_segment_size` / `_gb` | 8 GiB | Per-rank contribution in `embedded` mode; total pool size in `standalone-store` mode |
| `memory_capacity_blocks` | unset | Explicit block capacity for uniform DRAM stores |
| `local_buffer_size` / `_gb` | 1 GiB | Per-rank transfer staging reservation |
| `host_available_bytes` | unset | Optional cap on pool plus staging memory |
| `admission_policy`, `eviction_policy` | `always`, `lru` | Admission (`always` or `never`) and eviction (`lru` or `none`) |
| `save_policy` | `mooncake` | `mooncake` (missing prompt blocks), `once` (all prompt blocks) or `every_step` |
| `load_async`, `transfer_overlap` | `false`, `false` | Asynchronous transfer lifecycle and compute overlap |
| `num_nics`, `parallel_paths`, `transfer_utilization` | `1`, `1`, `1.0` | Path parallelism `max(num_nics, parallel_paths)` and bandwidth utilization in `(0, 1]` |
| `fixed_latency_us`, `bandwidth_bytes_per_s` | unset | Global protocol overrides (`protocol_latency_us` / `protocol_bandwidth_bytes_per_s` override per protocol) |
| `enable_lookup` | `true` | Toggle client lookup while keeping its embedded DRAM contribution |
| `lookup_async`, `lookup_latency_us` | `false`, 0 | A direct grouped client can defer admission during a configured metadata round trip. |
| `offload` | unset | Pluggable offload tier `{backend, name, config}` |
| `enable_offload`, `offload_tier`, `ssd_*` | `false`, `ssd` | Built-in SSD capacity, bandwidth and latency fields |

Mooncake resolves the longest complete prefix in its own key space before subtracting the GPU hit.
If the GPU holds A and the store contains only B and C, the missing A stops the external prefix lookup.
The generic tiered policy can combine a local GPU prefix with the remaining pages from L2 and L3.
A grouped Mooncake client defers a session's lookup when its pending save covers a matching prefix beyond the GPU hit.
The scheduler can admit other requests while preserving the order of deferred requests.
The check uses the conversation and replay scope, then compares the first missing cumulative block key.
Set `lookup_async` to true with a positive `lookup_latency_us` to model the separate prefix metadata request.
The scheduler retries after that delay, checks current object visibility and pins pages only on admission.
The archived operation counters cover save-side duplicate checks and omit this lookup, so the default adds zero time.
Planning a grouped load leaves the replacement order and transfer counters unchanged until admission.
A mixed read attributes each restored token to the tier of its selected block after trimming the sampling boundary.

Grouped `MooncakeStoreConnector` runs on PP1 deployments with `replica_num: 1`, byte-sized DRAM (`enable_offload: false`), `eviction_policy: "lru"`, `load_async: true`, `transfer_overlap: true` and `rdma` or `tcp`.

Each grouped embedded rank contributes one finite segment.
An object must fit in one segment, and the store reserves its bytes until release or eviction.
TokenSim approximates [Mooncake placement](https://kvcache-ai.github.io/Mooncake/design/store/mooncake-store.html) with seeded uniform sampling among segments with space.
`local_first` restricts that sample to the writer's node when possible.
Once all segments fill, the shared LRU reclaims unpinned pages on eligible segments.
Node identity combines the network name with the physical node index from the placement.
A grouped transfer pays host DMA plus one concurrent network transfer per remote node, with max-min bandwidth sharing across the sending and receiving lanes of the master.
Standalone stores share one queued link per direction.
Uniform embedded stores model aggregate local DRAM and host DMA.
The analytical timing paths use configured rates and omit competition with collectives.

### Measured operation profiles

The [GB200 prefill example](../../data/kv_transfer/mooncake_store_inferencex_gb200.json) selects a 128-lane profile and a 140 GiB embedded segment per rank.
Use `--kv_transfer_config data/kv_transfer/mooncake_store_inferencex_gb200.json` with the matching grouped workload.
Set `operation_profile` to `inferencex-gb200`, `inferencex-gb300` or a profile file path and set `profile_concurrency` to the workload's number of concurrent lanes.
The profiles describe direct grouped embedded RDMA calls in the InferenceX DeepSeek-V4-Pro-0813 workload.
They require the matching device and physical slot size.
The separate [calibration guide](../../scripts/validation/mooncake/README.md) gives the measurement scope, reproduction commands and holdout errors.
The default profiled mode (`profile_mode: "mean"`) charges a fixed cost per call plus a per-key cost fitted on aligned measurement intervals.
Set `profile_mode` to `sample` to draw from the smaller single-call dataset using the simulation seed, worker ID and operation.
The sample mode can substantially overestimate write tails at high concurrency.
The mean model also underestimates GB300 read and write time by about 24% at 512 lanes.
The measured call already includes transport, so physical link queues do not charge it again.
A host-staged tiered client needs its own network and media estimates.
The `mooncake_operations` result gives completed calls, keys, bytes and elapsed seconds for direct grouped access in both timing modes.
Analytical timing assigns zero duration to duplicate checks.
The admission rejection counter covers policy and capacity refusals, excluding duplicate keys.
The save check covers candidate pages published for that request in the current step.
A write can transfer fewer pages after deduplication.
The worker submits saves after completing the forward, so the simulator adds no extra GPU synchronization time.

## Queued uniform and tiered stores

`UniformAsyncStore` adds a transaction queue with optional `online_policy` (`reuse_threshold`, `read_priority`, `write_bytes_per_second`, `save_batch_bytes`, `max_backlog_bytes` and `prefetch`) for uniform PP1 serving.
Uniform stores count the unsharded KV bytes of a replica by default, including each distinct KV head once.
Host links move each tensor-parallel shard concurrently and the external network charges aggregate traffic.
Set `aggregate_tensor_parallel: true` to sum all physical shards including replicas or `false` for one rank's bytes.
Runs export `storage_io.jsonl`, `storage_request_io.jsonl`, `cache_control.jsonl` and `cache_control_summary.json`.

`TieredKVConnector` coordinates L1 GPU slots, per-rank L2 host DRAM (`l2_bytes_per_rank`, `staging_bytes_per_rank`) and a shared L3 service (`l3_bytes`, `backend`, `backend_bytes_per_second`, `backend_latency_us`, `network_bytes_per_second`, `network_latency_us`).
Set `l3_name` to separate independent pools with the same capacity and timing assumptions.
Clients of a single pool share its aggregate network and media budgets.
The result field `l3_services` reports a single lifetime snapshot for each pool used by the engine.
It includes warmup and completed tail writes.
Each worker's `shared_l3` entry in a replay window references the same pool totals.
Use the per-pool result to avoid adding these bytes once per worker.
The simulator caps a transaction at the submitting node's bandwidth.

The default `dram` medium uses 100 GB/s and 1 µs in each direction.
The `ssd` medium uses the storage library's read defaults of 7 GiB/s and 100 µs and write defaults of 3 GiB/s and 200 µs.
Earlier versions applied the DRAM defaults to both media.
Scalar `backend_bytes_per_second` and `backend_latency_us` override both directions, and `transfer_utilization` scales the scalar or default bandwidth.
To pass effective directional rates directly, supply `backend_config` and omit the two scalar overrides.
That object also accepts the options for a registered storage plugin or a `module:class` backend.
The service takes capacity from `l3_bytes` and supplies it to the plugin.
Host and network links keep their own utilization adjustment.

Set `backend` to `mooncake` to place L2 in front of a Mooncake master.
Use the nested `mooncake` object for the service capacity and protocol, including `master_server_address` to share a pool with a direct grouped client.
The defaults select asynchronous grouped access to a standalone store.
A tiered client keeps its own write policy, staging and host link.
This example combines a private 8 GiB host cache with a shared 256 GiB DRAM store.

```json
{
  "kv_connector": "TieredKVConnector",
  "kv_connector_extra_config": {
    "l2_bytes_per_rank": 8589934592,
    "write_policy": "write_back",
    "backend": "mooncake",
    "mooncake": {
      "master_server_address": "pool-a",
      "global_segment_size_gb": 256,
      "protocol": "rdma"
    }
  }
}
```

At workload completion, the simulator snapshots every client before submitting the remaining writes together.
Independent stores can drain in parallel.
Shared links and media queues arbitrate simultaneous traffic.
The final snapshot reports the completion time for each client alongside the pool's total committed bytes.

Supported `write_policy` modes are `write_through`, `write_back` (`high_watermark`, `low_watermark`, `watermark_eviction`), `write_around` and `selective_write_back`.

For direct Mooncake handoffs, physical placement determines the local or cross-node protocol delay.
The `mooncake_transferred_bytes` and `mooncake_p2p_latency` metrics count each physical handoff once at its sender.
The `connector_*` totals include the sender and receiver separately.

Result JSON files report `connector_*` transfer totals, `mooncake_*` store counters and `storage_metrics[master][instance]`.

## Queued transfer lifetime

For grouped caches and `UniformAsyncStore`, `connector.begin_load(request, boundary, hits)` returns a transfer handle.
Wait on `handle.completion` for the SimPy event that releases the source and destination references.
Calling `handle.cancel()` detaches the requesting reader and prevents publication of its destination.
The copy retains its own references until the active service finishes.
A repeated cancellation or a cancellation after completion returns `False`.

Grouped connectors submit pending pages with `submit_save()`.
Uniform connectors return one handle per accepted batch from `queue_save(keys, blocks)`.
Accepted writebacks own the source pages independently of the producer, so their handles reject cancellation.
A failed batch releases its reservations and discards newly inserted objects.
Previously completed batches stay visible.
A cutoff at the final page's completion time leaves that page pending until SimPy processes the completion event.

A queued connector owns the service duration and returns zero blocking save latency to the worker.
The default `online_policy.backend_includes_transport: true` uses the backend estimate directly for offloaded objects.
DRAM objects have no offload estimate and use the same host and network timing as synchronous uniform storage.
Set it to `false` to add one fixed transport latency and one transfer time per transaction.
Synchronous connectors return the blocking duration to the worker, which waits once before advancing.

## Storage backend plugins

Uniform Mooncake and `UniformAsyncStore` accept custom offload media via `offload` inside `kv_connector_extra_config`:

```json
{
  "offload": {
    "backend": "my_storage_package:ExampleBackend",
    "name": "flash",
    "config": {
      "capacity_bytes": 1099511627776,
      "bandwidth_bytes_per_s": 107374182400
    }
  }
}
```

`backend` accepts `module:Class` syntax or an alias registered via `StorageBackendFactory.register_backend(name, builder)`.
A backend implements `capacity_bytes`, `estimate_io(request: IORequest) -> IOCost` and `describe() -> dict` using contracts from `TokenSim.storage`:

```python
from TokenSim.config.validation import integer, number
from TokenSim.storage import IOCost, IORequest


class ExampleBackend:
    def __init__(self, config):
        if set(config) - {"capacity_bytes", "bandwidth_bytes_per_s"}:
            raise ValueError("unknown storage option")
        self.capacity_bytes = integer(config["capacity_bytes"], "capacity_bytes", minimum=1)
        self.bandwidth = number(config["bandwidth_bytes_per_s"], "bandwidth_bytes_per_s", positive=True)

    def estimate_io(self, request: IORequest) -> IOCost:
        return IOCost(request.nbytes / self.bandwidth)

    def describe(self) -> dict:
        return {
            "capacity_bytes": self.capacity_bytes,
            "bandwidth_bytes_per_s": self.bandwidth,
        }
```

See the [HBF plugin package](../../examples/storage/hbf/README.md) for a complete size-dependent bandwidth implementation.
