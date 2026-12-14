# TokenSim refactoring plan

**Approved implementation plan**

This plan implements the [simulation architecture](architecture.md).
The source inventory refers to TokenSim revision `37b9110389aaf3cf3223f2a1911610d05827bd45`.
The [validation report](validation.md) records the starting revision, implementation commits, reference checks and host measurements.

The target is a single Python executor for colocated and disaggregated serving on SimPy.
This plan covers independent model descriptions, operation placement, sessions, runtime efficiency and removal of experiment orchestration from the package.
The existing key-value (KV) cache and storage implementations remain in use.
Native engines, C++20 build dependencies and new storage performance models are deferred.

## Compatibility and ownership

| Surface | Proposed treatment |
| --- | --- |
| Command-line interface (CLI) | Accept new deployment files through `tokensim --cluster` and preserve workload flags, model identifiers and configuration overrides. |
| Cluster files | Translate worker groups, parallel layouts, execution domains and communication settings at the input boundary and report unsupported settings. |
| Workloads | Preserve trace selection, request identifiers, arrival scaling, AgentX replay order, cache namespaces and seeded routing. |
| Results | Derive legacy reports from shared execution records, preserving field names, units, optional sections, trace formats and replay logs for equivalent runs. |
| Internal Python imports | Update in-tree consumers as workers, planners, providers and executor classes change. |
| Experiment management | Retire the runner, checkpoint reuse, sweep management and runner-only options while retaining single-case execution and tracing. |
| Storage | Keep the existing connectors, device catalog, backend configuration and plugin loading behavior. |

The implementation should reuse modules with a single owner.
The paths in this table are relative to `TokenSim/` inside the repository.
Create a new module only when it has a caller in the same change.

| Current code | Destination and responsibility |
| --- | --- |
| `cli/run.py`, `cli/lifecycle.py`, `llm/engine/core.py` | Move ownership of a run and its SimPy environment into `simulation.py`, leaving argument parsing and output selection in the CLI. |
| `config/model_config.py`, `config/components.py`, `af/planning/layers.py` | Reuse model metadata and move logical operation definitions into `model/`. |
| `config/cluster_config.py`, `config/af/`, `af/runtime/`, `af/planning/` | Reuse topology and parallel calculations in `deployment/` to resolve physical bindings, layouts, capacities and immutable plans. |
| `af/caching/` | Adapt reusable templates for `deployment/` and bounded estimate caches for `latency/`. |
| `workload/user_request.py`, `llm/llm_request.py`, `af/serving/service.py` | Keep request and session identity in `workload/` and mutable progress and admission state in the scheduler. |
| `llm/llm_scheduler.py`, `llm/paged_scheduling.py`, `placement/`, `llm/dp_coordinator.py` | `scheduler/` owns routing, admission, batch selection and replica synchronization. |
| `llm/engine/worker*.py`, `llm/engine/af*.py`, `af/execution/`, `af/serving/` | `execution/` advances batches and dependencies using shared SimPy resources. |
| `af/providers/`, `af/communication/`, `af/calibration/` | Keep cost queries in `latency/` and `comm/`, calibrated service costs with their estimators, and resource waits in execution. |
| `block/`, `kv_transfer/`, `storage/`, `mooncake/` | Retain cache allocation, transfer and media behavior behind the completion contract. |
| `af/trace/`, `trace/`, `reporting/`, `results.py` | Emit shared records and build trace, console and serialized results from them. |

## Migration sequence

Each stage should leave the CLI runnable and have a separately reviewable diff.
Run the comparison cases affected by a stage before switching their production entry points.
Use isolated runs of the reference revision for comparisons so the deployed package never needs a permanent executor-selection flag.

### 1. Establish the reference cases

Save the input files or their hashes, exact invocation, seed, package versions, operator data provenance and output paths for each case below.
Capture the result JSON, request and batch order, relevant trace records, AgentX `replay/*.jsonl` and host resource measurements.
Use separate output directories for every case and repetition.

| Case | Existing reference | Additional check |
| --- | --- | --- |
| Colocated execution | [Runtime tests](../../tests/test_runtime.py) and [ragged decode](../../tests/test_ragged_decode.py) | Mixed prompt and decode rows retain valid work, padding and launch counts. |
| Tensor, pipeline and data parallelism | [Shared layout](../../data/clusters/8_a100/tp2_pp2_dp2.json) and [serving domains](../../tests/test_serving_domains.py) | Uneven layer counts, synchronized empty ranks and per-device capacity agree. |
| Prefill/decode separation (PD) | [Endpoint transport](../../tests/test_pd_endpoint_transport.py) and [grouped handoff](../../tests/test_grouped_pd_handoff.py) | Initial token time, receiver reservations, transferred bytes and cancellation agree. |
| Attention and feed-forward network (FFN) separation (AF) | [Half-duplex cluster](../../data/clusters/af/decode_half_duplex.json) and [colocation tests](../../tests/test_colocated_dense_reuse.py) | Test shared links, cross-owner batching, delayed peers and required reductions on colocated ranks. |
| Mixture of experts and specialized layers | [Expert assignments](../../tests/test_moe_routing_assignments.py), [compressed attention](../../tests/test_compressed_af.py) and [speculative acceptance](../../tests/test_mtp_acceptance.py) | Compare expert rows, routing draws, draft acceptance, grouped pages and peak workspace. |
| Agent sessions | [AgentX fixture](../../tests/fixtures/agentx_weka.jsonl) and [replay tests](../../tests/workload/test_agentx.py) | Cover repeated passes, parallel lanes, branch joins, warmup and cutoff during a transfer. |
| Storage and offload | [HBF tests](../../tests/test_hbf.py), [asynchronous store](../../tests/test_uniform_async_store.py) and [connector integration](../../tests/test_kv_transfer_integration.py) | Check visibility, failure cleanup, per-run isolation and medium versus network timing. |

**Acceptance** requires two runs of each deterministic reference case to agree under the [comparison rules](#comparison-and-rollback).
Record any existing discrepancy with a small reproducer before using that case as a reference.

### 2. Establish the single-run entry point and remove experiment management

Extract the run lifecycle from `cli/run.py` so Python callers and the CLI share environment construction, failure handling, time limits, storage drain and reporting.
Keep one fixed-batch entry point that accepts a model, deployment, batch size, context, step count and trace options.
It can delegate to the existing `af/factory.py` function until the shared executor supports that case.

1. Move the canonical JSON encoding and SHA-256 digest needed by `config/runtime_memory.py` into the configuration code.
   Keep key sorting, separators, character encoding and finite-number validation identical so saved profiles continue to match.
2. Change [the DeepSeek script](../../scripts/run_deepseek_mla.py) and [the LPX script](../../scripts/run_lpx.py) to invoke the single-case function directly for each requested batch.
   Retire checkpoint options and receipt fields explicitly and update the [model examples](../reference/models.md).
   Do not recreate a checkpoint manager under a new package name.
3. Move timing, statistics, trace format and disabled-trace cases from `tests/experiments/test_runner.py` to execution and trace tests.
   Delete runner-only tests with `TokenSim/experiments/` and `TokenSim/af/experiments.py` after the last consumer moves.

The ignored repository directory `experiments/mlsys27/` contains research artifacts and stays untouched.

**Acceptance** requires both scripts to produce the expected single-case metrics and traces.
Check that [runtime memory profiles](../../tests/workload/test_runtime_memory.py) retain their identities and no package or script imports the removed runner.

### 3. Introduce sessions at the workload boundary

Add the optional `Request.session` reference and construct each conversation once within its workload scope.
Use the following mapping when importing existing records.

| Input | Normalization |
| --- | --- |
| Explicit session metadata | Validate identifiers, parent links and roots, rejecting cycles and conflicting declarations. |
| Ordinary `chat_id` and `parent_chat_id` | Resolve conversation identity in the source namespace and preserve external identifiers for fixed routing maps and reports. |
| AgentX trace, pass, lane and conversation | Keep the deterministic conversation identity and resolve the parent from the replay graph because the legacy parent marker may contain a trace identifier. |
| AgentX `session_key` | Keep the trace, pass and lane tuple for replay-wide cleanup and existing group quotas. |
| Missing conversation metadata | Leave the session absent and keep independent request admission. |

Migrate sticky routing, consistent hashing, fixed mappings, quota accounting, movement policies and prefetch cleanup together.
Preserve the scope of each existing policy through explicit input mappings, including legacy fallback keys used for quota accounting.
Never infer a shared conversation from a matching cache salt.
Replace the request-specific `AFSession` counters with the same per-request progress used by scheduled work.

**Acceptance** requires siblings to overlap with distinct affinities, the parent to wait for the required join and replay cleanup to release only its own state.
Check a warm session after eviction, an identical prefix with a different salt, a sessionless request and repeated replay of one trace on two lanes.

### 4. Compile model and deployment into one plan

Extract operation names, dependencies, shapes, weights, KV geometry and legal fusion boundaries from existing model metadata.
Normalize legacy `worker_groups`, serving domains, `af.enabled`, physical worker mappings, directional precisions, batching rules and link settings before compiling a plan.
For legacy AF configurations, preserve complete prefill and the configured decode split.
The [placement rules](architecture.md#rule-resolution-and-validation) also allow a user to split operations in either phase.

Compile the plan without launching requests and compare it with current rank bindings, stage ranges, weight ownership, collective groups and memory budgets.
Use one physical identity for all aliases of a device and respect the existing restrictions on observed memory profiles.
Keep routing draws, dynamic shapes and queue decisions outside cached templates.

**Acceptance** requires equivalent legacy and proposed configurations to produce the same placement and capacity per device.
Add small independent cases for a split output projection, an expert subset and a prefill-only FFN split.
Reject ambiguous intersections, missing ranks, unsupported decompositions and invalid memory budgets with the offending rule and operation.

### 5. Run all placements through the shared executor

Migrate the following behaviors in order, comparing each group with the reference before retiring its old dispatcher.

1. Run an ordinary batch using the existing forward shapes, cost queries and scheduler step boundaries.
   Cover chunking, ragged rows, recomputation, speculative verification and data-parallel lockstep.
2. Add layout conversions, collective operations, pipeline dependencies and PD handoff.
   Preserve the separation between the initial token timestamp and subsequent KV transfer time.
3. Bind split operations to the same resource queues.
   Port cross-owner FFN batching, in-flight credits, routing snapshots, partial returns, peer barriers, calibrated host overheads and seeded timing variation.
   Preserve the `partial_return` and `vllm_afd` eligibility checks and failure behavior.
4. Route fixed-batch decode and multi-owner serving through the same submission function.
   Use explicit query and context lengths for recovery so the executor never needs to change request phase to obtain a particular cost estimate.

Consolidate computation and transfer estimates as each operation moves.
Keep measurement provenance, missing-shape reporting, prefix corrections, analytical fallbacks and topology-specific estimates.
Schedule contention once on the physical resources in the shared SimPy environment.

**Acceptance** requires every reference placement to use one executor and pass the result, timing and resource checks.
Carry forward the [fixed-cost scheduling tests](../../tests/protocol/execution/test_executor.py).
In that fixture, attention takes 2 milliseconds, the FFN takes 3 milliseconds and each transfer takes 1 millisecond, giving 7 milliseconds for one block.
Two overlapping blocks must finish in 10 milliseconds, which checks that independent work can overlap without double-booking the FFN.
Check a shared FFN batch with one cancelled owner, a half-duplex link with simultaneous submissions and a colocated tensor that still requires a reduction.
The protocol, communication, pipeline and precision cases have moved from `tests/af/` to `tests/protocol/`.

### 6. Verify storage integration and result construction

Connect the existing synchronous and asynchronous KV paths to the common completion and cancellation contract.
Keep [high-bandwidth flash (HBF) offload](../../data/kv_transfer/mooncake_store_hbf.json), [Mooncake peer transfer](../../data/kv_transfer/mooncake_p2p.json) and [Mooncake Store](../../data/kv_transfer/mooncake_store_embedded.json) as distinct integration cases.
Retain the current storage implementations and restrict changes to the calls needed by the shared executor.

Use the same completion records for the console, result JSON, request statistics and optional traces.
Preserve `pd_transport`, applicable `af_*` fields, trace sidecars, missing-shape reports and partial-run diagnostics.
Check that warmup counters cannot mutate the saved measurement boundary and that trace collection leaves simulated times unchanged.

**Acceptance** covers completion, cancellation, failure, a cutoff exactly at completion time and a drain after the last request.
Verify that pages stay pinned during transfer, incomplete pages stay invisible, reservations balance and a connector-owned delay is charged once.

### 7. Reduce Python overhead and remove obsolete paths

Measure the consolidated executor before changing allocation or event frequency.
Share static templates, bound shape caches, stream trace records and release finished requests after reporting and replay consumers finish.
Keep exact percentile samples and required output fields.
Enable automatic event coalescing only for intervals that pass the [execution and timing rules](architecture.md#simulation-time-cost-and-memory).

Remove `AFEngineMixin`, `AFComputeWorker`, `AFExecutor`, `ModelAFExecutor`, `AFService`, `AFRuntimePlan` and the per-layer `AFExecutionDAG` once callers and unique tests have moved.
Audit imports in scripts, cache managers, trace archives and reporting before removing the remaining `TokenSim/af/` package.
Keep compatibility parsing and legacy output names at the boundaries.
Update the [serving guide](../guides/serving.md), [AF guide](../guides/attention-ffn.md), [workload guide](../guides/workloads.md) and [storage guide](../guides/kv-storage.md) with the shipped interfaces.

**Acceptance** requires the full reference matrix and repository checks to pass with SimPy as the sole event engine.
Report wall time and memory for each case and account for any repeatable regression before enabling an optimization.

## Comparison and rollback

Follow the [repository validation rules](../../CONTRIBUTING.md#changes-that-affect-simulated-results) for every result-preserving change.

- Compare parsed result JSON and ordered AgentX replay records exactly, excluding only fields that measure host execution time such as `simulator_wall_time`.
  Keep simulated durations, event order, request identifiers, generated token counts, cache counters and termination reasons in the comparison.
- Compare detailed traces for the selected small cases, including physical resource occupancy, queue waits, communication bytes and dependency order.
  For new placements without a reference, derive expected ownership, bytes and completion order from a small hand-calculated case.
- Treat a mismatch as a reason to inspect the earliest divergent event.
  If the reference contains a defect, separate the correction from the migration and document the expected and measured differences with a regression test.
- Keep the previous working entry point until its replacement passes the affected cases.
  Revert the isolated change or disable the affected optimization on failure and retain the reproducer.
  Do not maintain two production execution paths after migration.

### Simulator performance checks

Use the same host, interpreter, input, seed, trace settings and operator data for both revisions.
Run each case in a fresh process, alternate revisions and collect at least five paired runs after warmup.
Record end-to-end wall time, time spent in the simulation loop, peak resident set size (RSS), output tokens per second of wall time and SimPy events per completed output token.
Measure event counts separately when instrumentation changes execution cost.
Report the median and range for each case and repeat noisy comparisons.

For memory growth, increase the number of completed requests at fixed concurrency, bounded input buffering and a fixed cache capacity.
Separate retained output arrays, exact quantile samples and trace files from live request, event and KV state.
Run with tracing disabled and repeat a small case with full tracing to detect unintended retention.
Compare the original revision, the shared executor and each optimization independently.
These measurements guide the choice of optimizations and any later work on a native engine.
