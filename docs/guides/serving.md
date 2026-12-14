# Parallelism and worker layouts

TokenSim accepts an explicit deployment in YAML or JSON and existing cluster files with `worker_groups`.
The [simulation architecture](../design/architecture.md) describes the shared SimPy executor.

## Place model operations

Run the three requests in the example trace on eight devices.

```bash
tokensim \
  --model llama-3-8b \
  --cluster data/deployments/paf.yaml \
  --workload_type qwen_jsonl \
  --dataset_path dataset/qwen_example.jsonl \
  --request_count 3 \
  --latency_backend analytical \
  --verbose none \
  --results_path results/paf
```

[The deployment file](../../data/deployments/paf.yaml) assigns devices 0–1 to prefill, devices 2–3 to decode and devices 4–7 to the decode feed-forward network (FFN).
The FFN rule covers all layers.
The model stays unchanged when you replace this deployment with [one tensor-parallel pool](../../data/deployments/tp8.yaml).
`Deployment.load` reads the supplied path relative to the current working directory.
Use `Deployment.from_mapping` for a Python dictionary.

```python
from TokenSim import Deployment, Model, Simulation, Workload, compile_plan

model = Model.load("data/models/llama-3-8b.yaml")
deployment = Deployment.load("data/deployments/paf.yaml")
plan = compile_plan(model, deployment)
print(plan.placement.lookup("decode", 0, "gate_proj").devices)
print(plan.transfers("decode", 0, "ffn_norm", "gate_proj"))

result = Simulation(
    model=model,
    deployment=deployment,
    workload=Workload.load(
        "dataset/qwen_example.jsonl",
        format="qwen_jsonl",
        request_count=3,
    ),
    results_path="results/paf-python",
).run()
print(result.termination_reason, result.request_count)
```

Calling `compile_plan` is optional when running a simulation.
The inspection above returns devices `(4, 5, 6, 7)` and one 8,192-byte activation copy per receiving rank.
Each copy carries a complete row of 4,096 bfloat16 values to one rank that executes a shard of the projection.
`plan.transfers` describes one intra-layer dependency for the chosen replicas and row count.
Its endpoints are worker IDs, which `plan.worker_ids` maps from device indices.
Use `rows` for the rows selected by a route, `expert` for a routed expert and `source_replica` or `target_replica` for a different replica.
For rank protocols, inspect `plan.rank_layout` and the configured links.

`placement.default` selects a pool for every otherwise unassigned operation.
An entry under `prefill` or `decode` restricts the rule to that phase.
The [selector rules](../design/architecture.md#rule-resolution-and-validation) allow explicit layer ranges, expert subsets and individual operations.
A narrower rule wins by set inclusion.
If two rules overlap without either covering the other, assign the intersection explicitly.
The compiler reports missing assignments and incompatible splits.
Set parallelism inside each explicit pool in both Python and the CLI.
The compiler checks the physical memory budget and the operator families required by `table_only`.
It checks individual table keys when the scheduler supplies the batch shape.
Inspect `plan.groups` by worker ID, `plan.budgets` by device index and `plan.page_limits` by pool name and replica index.

Equivalent pool aliases and explicit counts that match the default layer partition share a physical placement.
Prefill and decode rows can share a batch when their placements agree.
A complete forward can reuse its cost estimate while the executor schedules each collective against the physical ports it uses.

Use paged attention for mapped prefill/decode handoffs.
The default connector and `P2PConnector` use the device topology when no endpoint limits are supplied.
An explicit `pd_endpoint_limits` configures shared bandwidth limits.
On the default topology, activation copies, KV copies and collectives compete for the same ports.
A hierarchical collective reserves ports at each participating level for its modeled duration.
Full-duplex links have independent send and receive lanes.
Half-duplex links share one lane per endpoint.
The operation scheduler uses independent replicas and the generic expert backend.
Keep fused compressed attention and multi-head latent attention (MLA) on a complete forward or a supported [rank protocol](attention-ffn.md).

### Shared devices and operation batches

With uniform paged KV, a prefill pool on devices `[0, 1]` and a decode pool on devices `[1, 2]` can share device 1.
The two schedulers own distinct request queues and KV allocations.
Their compute and communication reservations use the same physical device and ports.
The compiler counts shared weight shards once and budgets the peak live tensors of each concurrent owner.
A physical KV byte limit applies to the combined allocations on the device.
An explicit token quota that exceeds physical capacity fails during compilation.

The following deployment sends the feed-forward work of two replicas to one device.

```yaml
hardware:
  device: h100_sxm
  count: 3
  topology: hgx_h100_8x_ndr
pools:
  attention:
    devices: [0, 1]
    dp: 2
  ffn:
    devices: [2]
    batching:
      wait_us: 20
      max_tokens: 32
      max_inflight: 2
placement:
  default: attention
  ffn: ffn
```

The queue starts the waiting window when a slice has received its inputs.
Two 16-row projections can share one launch if both become ready within 20 microseconds.
The queue closes the batch when it reaches 32 rows or the deadline expires.
Each owner receives its own output rows.
The pool allows two in-flight slices, including slices waiting for input transfers.
A cancellation removes a waiting owner and lets any running shared kernel finish.

The `batching` settings apply to individually placed row operations and asynchronous expert groups shared by data-parallel replicas.
An attention kernel retains the request and context shapes of its scheduler batch.
By default a shared queue combines simultaneously ready inputs, derives the row limit from the owners' scheduling budgets and imposes no additional in-flight limit.
Each trace member retains its own dependencies.
Count events with the same `execution_group_id` once when measuring physical service or resource occupancy.

## Existing worker groups

Existing cluster configurations retain their role, parallel layout, transport and protocol settings.
The following options describe those files.

### Worker roles

| Role | Scheduling behavior |
| --- | --- |
| `hybrid` | Executes both prompt processing (prefill) and token generation (decode) |
| `prefill` | Executes prefill and hands off KV state to decode workers |
| `decode` | Receives KV state and executes decode |

Select pool placement policies with `--prefill_worker_pool_type` (default `round_robin`) and `--decode_worker_pool_type` (default `least_gpu_memory`; `balanced_load` is also supported).

## Tensor, pipeline, data and expert parallelism

Configure shared-layout parallelism in the cluster JSON or override individual axes on the CLI:

```bash
tokensim \
  --batching paged-attn \
  --request_count 8 \
  --cluster ./data/clusters/8_a100/tp2_pp2_dp2.json \
  --model ./data/models/llama-7b.yaml \
  --qps 10 \
  --verbose none
```

When multiple ranks are configured in a shared layout, `sum(worker_groups[*].num_workers)` equals `tensor_parallel_size * pipeline_parallel_size * data_parallel_size`.
Global rank order varies tensor parallelism (TP) fastest, followed by pipeline parallelism (PP), then data parallelism (DP).

| Field in `parallel_config` | Default | Meaning |
| --- | --- | --- |
| `tensor_parallel_size` | `1` | Intra-layer TP shard count per replica |
| `pipeline_parallel_size` | `1` | Contiguous layer stages per replica |
| `data_parallel_size` | `1` | Replica count |
| `data_parallel_rank`, `data_parallel_size_local` | `0`, `1` | Recorded deployment rank and DP ranks per node |
| `tensor_parallel_collective_latency_scale` | `1.0` | Multiplier on TP collective latency |
| `pipeline_parallel_activation_latency_scale` | `1.0` | Multiplier on PP stage-transfer latency |
| `enable_expert_parallel` | `false` | Distribute mixture-of-experts (MoE) routed experts across ranks |
| `expert_parallel_scope` | `global` | `global` (`TP * DP` stage ranks) or `per_dp` (each replica's `TP` ranks) |
| `expert_parallel_size` | scope size | Ranks per expert-parallel (EP) group |
| `expert_placement_strategy` | `linear` | `linear` contiguous blocks or `round_robin` |
| `all2all_backend` | `allgather_reducescatter` | `allgather_reducescatter`, `naive`, `deepep_high_throughput` or `deepep_low_latency` |

- **Tensor parallelism**: shards projections, attention heads, dense FFNs and KV capacity across TP ranks, adding post-attention and post-FFN all-reduces (replaced by EP dispatch/combine on EP MoE layers).
- **Pipeline parallelism**: partitions layers across PP stages (assigning remainder layers to early stages), charges point-to-point activation transfers between stages and places the vocabulary output head on the final stage.
- **Data parallelism**: schedules requests on each replica's `TP=0, PP=0` leader within the smallest rank KV pool.
  Use `--sticky_sessions`, `--router_policy consistent_hash` or `--router_policy fixed_mapping --router_mapping_path FILE` for conversation affinity.
  `--dp_lockstep` synchronizes steps across hybrid PP1 replicas (checking completion every `--dp_sync_interval` steps, default 16).

Asynchronous expert groups price the rows that have reached dispatch for the layer.
Synchronized groups sum valid rows and expert assignments across participating replicas in each group.
Idle replicas contribute zero routed rows even when the synchronized step runs a dummy batch.
A tensor-parallel shard of a replica shares that replica's input rows.

## Independent prefill and decode domains

Dedicated `prefill` and `decode` worker groups can each declare their own `parallel_config` and `kv_transfer` when top-level `parallel_config` is omitted:

```json
{
  "num_workers": 16,
  "topology": "gb200_nvl72",
  "networks": {"fabric": "ethernet800Gb"},
  "worker_groups": [
    {
      "name": "P",
      "role": "prefill",
      "hardware": "gb200",
      "num_workers": 8,
      "network": "fabric",
      "parallel_config": {
        "data_parallel_size": 8,
        "data_parallel_size_local": 8,
        "enable_expert_parallel": true,
        "expert_parallel_scope": "global",
        "expert_parallel_size": 8
      }
    },
    {
      "name": "D",
      "role": "decode",
      "hardware": "gb200",
      "num_workers": 8,
      "network": "fabric",
      "parallel_config": {
        "data_parallel_size": 8,
        "data_parallel_size_local": 8,
        "enable_expert_parallel": true,
        "expert_parallel_scope": "global",
        "expert_parallel_size": 8
      }
    }
  ],
  "kv_transfer": {
    "kv_connector": "NoopConnector",
    "kv_connector_extra_config": {
      "pd_endpoint_limits": {
        "send_bytes_per_second": 50000000000,
        "receive_bytes_per_second": 50000000000,
        "fabric_bytes_per_second": 400000000000
      }
    }
  }
}
```

Collectives stay isolated within each domain, and P/D handoff routes completed prefills into the destination domain's DP space.
With `pd_endpoint_limits`, `EndpointFabric` shares sender, receiver and fabric bandwidth across active transfers while pinning source pages and reserving receiver slots until DMA completes.
Prefill samples the initial output token on completion; handoff transfer and decode scheduling contribute to the subsequent inter-token interval.
Results report per-domain layouts and transport flows under `parallel_serving_domains`, `moe_serving_domains` and `pd_transport`.

## Topologies and communication reporting

Clusters reference hierarchical topologies in `data/topologies/*.yaml` (with optional `device_indices`) or synthesize a two-level node/network hierarchy from `networks` and `data/topologies/links.yaml`.
Results record `parallel_config`, `parallel_groups`, `parallel_link_type_counts`, `parallel_comm_match_type_counts` and per-phase synchronization latencies.
See [Operator latency and data packages](../reference/operator-latency.md#communication-models) for collective lookup and analytical formulas.
