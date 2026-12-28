# TokenSim simulation architecture

**Approved design**

This document specifies the target Python interfaces and execution semantics.

The [serving guide](../guides/serving.md#place-model-operations) shows the shipped interface.

## One simulation

TokenSim runs one model, deployment and workload on a single SimPy environment.
The model describes the computation independently of the hardware.
Changing where an operation runs can introduce communication, synchronization or a new batching opportunity without changing the executor.

```text
Model + Deployment ── compile once ──► ExecutionPlan
                                           │
Workload ──► Scheduler ── batch ──► Executor ◄┘
                 ▲                     │
                 └── completions ──────┘
             One SimPy clock and shared resources
```

The scheduler consults the key-value (KV) cache manager during admission.
The executor queries service times, acquires physical resources and reports completion to the scheduler.
Metrics and optional traces observe those transitions without scheduling additional model work.

The Python entry point accepts explicit paths from the caller's working directory.
The deployment example below matches [paf.yaml](../../data/deployments/paf.yaml).

```python
from TokenSim import Deployment, Model, Simulation, Workload

simulation = Simulation(
    model=Model.load("data/models/llama-3-8b.yaml"),
    deployment=Deployment.load("data/deployments/paf.yaml"),
    workload=Workload.load(
        "dataset/qwen_example.jsonl",
        format="qwen_jsonl",
        request_count=3,
    ),
)
result = simulation.run()
```

The command-line interface (CLI) accepts this deployment through `--cluster data/deployments/paf.yaml` and uses the same validation, simulation loop and result construction as Python.
The public model loader reuses the existing [model catalog](../reference/models.md) and `ModelSpec`.
Deployment files in YAML or JSON and Python mappings normalize to the same data.
Names such as `af_split` carry no hidden defaults.

## Model and deployment

A model exposes ordered operations, their input and output tensors, weight references, KV access and dependencies.
Repeated layers share definitions, with explicit overrides for layer geometry and components.
For example, a dense layer can expose attention projections, the attention kernel, residual additions, normalization and a feed-forward network (FFN).
A mixture-of-experts (MoE) layer can expose routing, shared experts, routed experts and weighted combination.
The model declares legal fusion boundaries.
The cost model checks whether the selected backend can estimate the resulting operations.

A **pool** groups devices that can run a set of operations with a given parallel layout.
Placement selects an eligible pool for each logical operation.
At run time the scheduler selects a replica in that pool, subject to cache ownership and available capacity.
Several pools can reference the same physical device only through an explicit mapping to that device.
All such references share its memory budget and execution queues.

| Placement dimension | Meaning |
| --- | --- |
| Phase | Prefill builds the input context and decode generates subsequent tokens. |
| Layer | A zero-based layer number or a half-open interval `[start, stop)` restricts a rule. |
| Operation | A model-defined group such as `ffn` or a named operation such as `o_proj` selects work. |
| Expert | An expert index or range selects a subset of routed experts in an MoE layer. |
| Pool layout | Tensor parallelism (TP), pipeline parallelism (PP), data parallelism (DP) and expert parallelism (EP) assign work to ranks. |
| Physical mapping | Device identities and topology determine which ranks share capacity or require a transfer. |

### A deployment on eight devices

This configuration uses the [Llama 3 8B model](../../data/models/llama-3-8b.yaml) and the [eight-device H100 topology](../../data/topologies/hgx_h100_8x_ndr.yaml).
Pool names are local to the file.

```yaml
hardware:
  device: h100_sxm
  count: 8
  topology: hgx_h100_8x_ndr

pools:
  prompt:
    devices: [0, 1]
    tp: 2
  token:
    devices: [2, 3]
    tp: 2
  dense:
    devices: [4, 5, 6, 7]
    tp: 4

placement:
  default: prompt
  decode:
    default: token
    ffn: dense
```

The model has 32 layers.
The rule for `decode.ffn` applies to all 32, so no layer ranges appear in the file.
On this dense model, the FFN group includes the gate, up and down projections and the intervening activation.
All other decode operations, including residual additions and the output head, run in `token`.
With PP set to its default of one, each pool covers the full layer range of its assigned operations.
Setting PP to two for a pool covering all layers would assign layers 0–15 and 16–31 to successive stages of that pool.
The [existing stage partitioner](../../TokenSim/config/cache_config.py) also supports explicit counts such as `[12, 20]`.

The table shows resolved pool assignments for common choices of placement.
Here `G`, `P`, `D`, `A` and `F` are arbitrary pool names.

| Deployment | Prefill attention | Prefill FFN | Decode attention | Decode FFN |
| --- | --- | --- | --- | --- |
| Colocated | G | G | G | G |
| Prefill/decode separation (PD) | P | P | D | D |
| Attention/FFN separation (AF) in both phases | A | F | A | F |
| Complete prefill with separate decode attention and FFN (PAF) | P | P | A | F |
| Separate prefill FFN | G | F | G | G |

### Rule resolution and validation

The compact placement syntax expands to rules over phase, layer, operation and expert.
An omitted selector matches all applicable values.
An explicit rule can restrict any combination of these selectors.
For example, adding this entry under `placement` moves the attention output projection of the last two decode layers to `dense`.

```yaml
rules:
  - phase: decode
    layers: [30, 32]
    operation: o_proj
    pool: dense
```

1. Expand group names into model operations and resolve selectors against the model.
   Reject unknown operations, empty matches, invalid ranges and missing pools.
2. For each operation, a rule that covers a strict subset of another rule's work takes precedence.
   If equally specific or overlapping rules still select different pools, reject the conflict and show the affected operations.
   A user can resolve an overlap by assigning the intersection explicitly or by removing a duplicate rule.
   File order never breaks a tie.
3. Check complete coverage, rank counts, pipeline partitions, expert ownership, topology reachability and device budgets.
   EP groups use the configured stage ranks and do not create extra devices.
4. Resolve the required layouts, casts and communication for every dependency.
   If a split breaks a fused measurement, require a legal decomposition with a supported cost source under the configured fallback policy.
   Report the selector, operation and incompatible layouts when validation fails.

For example, a rule for all decode operations and a rule for all FFNs overlap on decode FFNs.
An explicit `decode.ffn` rule resolves that intersection.
The compiled plan exposes the winning rule, pool, ranks, tensor layout and transfers for each selected operation.
This lets a user inspect a placement before issuing requests.

## Execution plan and shared executor

`compile_plan(model, deployment)` builds immutable templates for distinct layer structures and placements.
Each template records operation dependencies, eligible ranks, layout transitions, resource identities and required synchronization.
Weight allocation and KV layout are derived from the same physical mapping used for execution.
The plan stores formulas for dynamic shapes and routes.
It never stores the queue state, selected experts or timing of a previous batch.

An active batch carries a template reference, a position in the plan, the selected replica, request slices and outstanding dependencies.
The scheduler records the current phase separately from the work required by each slice.
A decode request recovering lost context can run a context-building query without repeating the initial prefill handoff or emitting another initial token.
Each slice includes the valid query rows, cached context, padding, recomputation and rows that require logits.
The executor can group compatible slices in one launch and retain their individual progress.

### A request on the eight-device deployment

This walkthrough uses the base deployment without the optional projection override.

1. The scheduler admits the prompt on devices 0–1 after checking prefix hits and reserving the missing KV capacity.
   It can split a long prompt into chunks according to the token budget.
2. Completion of the final prompt chunk produces the initial output token.
   A request with more output to generate needs its KV at the selected decode attention ranks on devices 2–3.
   The transfer pins the source pages, reserves receiver capacity and publishes the received ranges on completion.
3. Decode attention produces activations for the FFN on devices 4–7.
   The plan transforms the TP layout from two ranks to four, then returns the FFN output in the layout required for the residual addition.
   The next layer waits for its own inputs, allowing independent work to overlap.
4. Sampling commits the generated token once.
   The scheduler can admit new requests, preempt work or form a new batch at the next scheduling boundary.

Consider a single valid decode row in this model with a 4,096-element hidden vector stored in the 16-bit bfloat16 (BF16) format.
Its logical activation contains `4096 × 2 = 8192` bytes.
The transfer model derives bytes on each physical link from the source and destination shards, replication and wire precision.
Charging the full vector once for every pair of ranks would overcount a partitioned transfer.

| Dependency | Required work |
| --- | --- |
| Same physical data and compatible layout | Reuse a live buffer while retaining required reductions and synchronization. |
| Changed placement or layout | Insert the necessary copy, cast, redistribution or collective for the tensor slices. |
| KV required on another replica | Move missing valid ranges once per ownership transition and preserve their lifetime across layers. |
| Routed expert inputs | Freeze the routing decision for that step, dispatch the selected rows and combine each contribution once. |
| Shared compute, memory or network resource | Queue against its physical identity using the configured capacity and direction. |

### Scheduling and protocol behavior

The scheduler handles routing, admission and request batching, including continuous batching, chunked prefill, speculative decoding and synchronized DP steps.
One scheduler owns the request's progress at a time.
During a phase handoff the transfer holds the request until the destination can admit it, and a remote operation returns its output to the current owner.
An operation queue can combine ready slices from several owners when layer, weights, shape constraints, precision and protocol agree.
The queue respects a token limit, waiting deadline and in-flight credit limit.
Each returned slice retains its originating request and destination, even if another owner cancels.

The [existing protocols](../guides/attention-ffn.md) specify extra dependencies beyond placement.
Their configuration expands into batching, routing, return and synchronization rules for the same executor.

| Protocol | Behavior to preserve |
| --- | --- |
| `partial_return` | Route on the configured side, batch compatible work across owners, and return partial outputs for weighted combination at the attention owner. |
| `vllm_afd` | Route and combine at the FFN pool, return one combined vector per token and synchronize the configured peers each round. |

Preserve each protocol's eligibility checks, including the restrictions on parallelism, precision and expert layout in `vllm_afd`.
The compiler rejects conflicting placement and protocol rules before a run.
The executor has no branch on deployment names such as PD or AF.

## Sessions and workload replay

A `Session` represents one conversation.
Requests share an optional reference to an immutable `Session(id, parent_id, root_id)`.
A root has no parent and uses its own identifier as `root_id`.
Each child has a distinct identifier and inherits its parent's root.
The loader resolves parents within the workload scope and rejects cycles and contradictory parent assignments.

| Decision | Input |
| --- | --- |
| Per-request completion and cancellation | Unique request identifier |
| Conversation affinity | Session identifier and eligible pool, with separate bindings for each phase |
| Whole-task statistics or shared quota | Root identifier or an explicitly scoped replay key |
| Request release | Arrival time, workflow predecessors, branch joins and delays |
| Prefix reuse | Model, isolation namespace, reuse group, compatible KV layout and ordered prefix hashes |

For example, two tool calls can share a root and run concurrently in distinct child sessions.
The parent resumes when its workflow join is satisfied.
An affinity match can select a replica whose earlier KV pages have already been evicted, so admission must check residency again.
A request without a conversation identifier can run without a session.

The [AgentX loader](../../TokenSim/workload/agentx_replay/lifecycle.py) scopes a replay by trace, pass and lane.
The conversation identifier within that scope distinguishes siblings.
The loader must preserve replay-wide cleanup and quota keys separately from the conversation bindings.
When a session expires, release idle bindings after pending transfers and workflow references finish.
Cache eviction follows the configured cache policy.

## KV capacity, transfer and storage

For each physical device, charge resident weights, peak concurrent workspace and reserved KV bytes against usable memory.
Count physically shared allocations once and keep independently materialized replicas distinct.
An observed runtime KV budget already accounts for the reservations recorded in its deployment profile.
Apply it only after validating the profile identity.
The KV layout describes page groups, head sharding, sliding windows and component state so that allocation, transfer and eviction agree on the ranges they reference.

| Owner | Interface and responsibility |
| --- | --- |
| Cache manager | Look up valid prefixes, reserve capacity, pin references, publish completed ranges and release or evict pages. |
| Transfer connector | Submit a load, save or peer transfer with source, destination, ranges and layout, returning a completion event and cancellation handle. |
| Storage backend | Retain [`capacity_bytes`, `estimate_io(IORequest)` and `describe()`](../../TokenSim/storage/interfaces.py) for medium capacity, service time and normalized configuration. |

An asynchronous operation owns its page references until it completes or acknowledges cancellation.
An interrupted request detaches from the operation without freeing a buffer in use.
Failed or cancelled destinations remain unavailable for lookup, and each reservation is released exactly once.
An existing connector that schedules a complete transfer retains ownership of that interval.
When a connector supplies individual costs, SimPy schedules each media, network and queue interval once and honors any permitted overlap.

The [HBF plugin](../../examples/storage/hbf/README.md) models high-bandwidth flash (HBF) for KV offload through the media interface.
Device-side HBF configurations remain in the [device catalog](../../data/devices/hbf/).
The [Mooncake connectors](../guides/kv-storage.md) cover direct peer handoff and distributed cache access through separate configurations.
A direct peer handoff counts valid KV bytes and deducts a resident prefix once the destination pins its pages.

### Shared L3 storage

An [L3 service](../../TokenSim/kv_transfer/storage/l3.py) owns the remote store, service queues and byte counters for a pool in one simulation.
The pool identity selects the provider and store name.
Clients of a pool must agree on the physical resources.
A separate key namespace isolates models, cache layouts, parallel shards and tenant data inside the pool.
Compatible data-parallel replicas can reuse one another's published pages.

The [page view](../../TokenSim/kv_transfer/storage/pages.py) maps logical GPU keys to a physical backing store and preserves the location of each acquired copy.
A page carries both the useful payload size and the bytes reserved on its medium.
A write claims the allocation at submission and makes it visible after the copy completes.
An in-flight read pins its source through the last transfer even if the requesting session is cancelled.
The tiered client controls private L2 admission, writeback and promotion.

The [Mooncake service](../../TokenSim/mooncake/service.py) specializes the shared service with master-scoped capacity, placement and operation timing.
An embedded pool allocates each grouped object in one rank's segment.
An analytical copy uses the host queue and the remote node lanes it crosses.
An optional measured profile prices a complete direct store call, including its transport time.
A staged L2 transfer needs separate costs because its endpoints differ from those of a direct call.

For example, a writer can admit a page to its private L2 while another replica shares the same L3 namespace.
Under writeback, the reader can use that page only after it reaches L3.
A missing full-attention page breaks the prefix even if later pages are present.
The [CPU replay](../../scripts/validation/mooncake/README.md) compares this effect under different write policies and session routing.

## Simulation time, cost and memory

SimPy owns the event queue, resource waits, cancellation and clock for the entire run.
Keep SimPy calls in the run loop, scheduling and resource processes, replay and connector integration so that model definitions, placement and cost queries remain independent of the clock.
A future engine can reuse these inputs and the event-order tests.
This design keeps SimPy as the only event engine and introduces no native extension or engine plugin interface.

- Settle ordinary callbacks at a timestamp before the existing [DP scheduling boundary](../../TokenSim/scheduler/dp_coordinator.py).
  Preserve deterministic submission order and seeded random streams.
- Respect the [run deadline](../../TokenSim/execution/lifecycle.py) as a half-open interval.
  Work at the cutoff stays unfinished, and cleanup cannot extend the cutoff.
- Compute queries identify the operation, valid rows, context lengths, tensor shapes, precision, parallel layout and target device.
  Transfer queries identify the participating ranks, tensor slices, wire precision, route and communication algorithm.
  Both return service duration and provenance, including measurement, interpolation, extrapolation or analytical estimation.
  Account for queue waits at resource acquisition and preserve the critical path when operations overlap.
- Exact execution is the default.
  The executor may combine adjacent work only when resource occupancy, completion order, random draws, reported costs and observable timestamps remain identical.
  Keep every boundary that can release capacity, wake an owner, change batching or emit a required trace record.
  Approximation requires an explicit user choice.
- Share templates and bound shape caches.
  Scope cached estimates to a model, deployment, data package and estimation policy, and include every shape or routing input that can change a cost.
  Apply random timing variation after lookup so cache hits preserve the sequence of draws.
  Stream input when the workload permits it and release completed request state after all consumers finish.
  Preserve exact quantiles and required per-request output using compact samples or streamed records.
  Full traces and retained output can grow with run length and must be accounted for separately.

The result records the request observation interval, elapsed simulated time including any allowed drain, termination reason and simulator wall time separately.
The console, serialized result and replay logs use the same completion events and measurement window.
Trace collection must leave scheduling and simulated results unchanged.
