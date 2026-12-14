# TokenSim refactoring validation

The reference used the tracked files at `37b9110389aaf3cf3223f2a1911610d05827bd45`.
The two design drafts were untracked at the start of implementation.
The measured implementation is `bab2744d492ca7cae5cec7574648928f34d2ea46` on `refactor/architecture`.
The reference and measured implementation produced identical outputs in 17 paired scenarios after excluding host time.
Two separate regression tests document intentional changes to prefill routing and page visibility.

Median process time fell in 16 of 17 scenarios.
The attention and feed-forward network (FFN) split took 1.48% longer, with a 1.10% increase in the repeat run.
For 5,000 sequential requests, peak resident memory fell from 81.64 to 58.74 MiB (28.06%).
The simulation loop for that workload took 4.61% longer and total process time fell by 1.03%.
These are host measurements, distinct from simulated service time.

## What changed

| Area | Commits | Implementation |
| --- | --- | --- |
| Run and results | `0847b71`, `0443532`, `d45c0ef`, `796e209` | [Simulation](../../TokenSim/simulation.py) owns one SimPy environment, [request statistics](../../TokenSim/reporting/request_metrics.py) feed the reports and [fixed batches](../../TokenSim/execution/fixed_batch.py) run without experiment checkpoints. |
| Workloads | `dafcfe7`, `505d519`, `db517f5` | [Session](../../TokenSim/workload/session.py) carries conversation identity and lineage, and the [request source](../../TokenSim/workload/source.py) constructs execution state on arrival. |
| Placement | `a00c424`, `53899ef`, `671e3bf` | [Model operations](../../TokenSim/model/operations.py) and [placement rules](../../TokenSim/deployment/selectors.py) produce a [plan](../../TokenSim/deployment/compiler.py) with physical worker bindings. |
| Scheduling and execution | `796e209`, `40f08df`, `a3a24f7`, `bab2744` | The [scheduler](../../TokenSim/scheduler/engine/core.py) submits work to one [executor](../../TokenSim/execution/executor.py) for complete forwards, individual operations and protocol dependencies. |
| Storage and compatibility | `505d519`, `539f3f0`, `6f0f8c8` | [Asynchronous transfer completion](../../TokenSim/kv_transfer/connectors/transfer.py) governs pin release while existing connector settings, result schema names and [archive record identities](../../TokenSim/trace/binary_archive.py) remain readable. |

The compact [deployment examples](../guides/serving.md#place-model-operations) place operations by phase, layer and expert.
The compiler rejects ambiguous placement and unsupported decompositions.
Individual operation scheduling requires independent replicas and generic expert costs.
Fused compressed attention and multi-head latent attention use complete forwards or supported rank protocols.
The existing [protocol input](../guides/attention-ffn.md) supplies cross-owner batching, directional precision and peer barriers.
A placement rule alone never selects a return protocol.
The implementation keeps SimPy and the existing high-bandwidth flash (HBF) and Mooncake models.
The package-level experiment runner was removed.
The ignored `experiments/mlsys27/` research artifacts were left in place.

## Correctness checks

- Black 24.2.0 checked 514 Python files and the full unittest run passed 524 tests.
  The reference suite had one intermittent failure in the retired runner's `test_input_change_during_execution_is_not_committed`, which passed in isolation.
- Two runs of the reference agreed on all 16 default cases.
  Each candidate case matched the reference JSON and sidecars, including ordered AgentX replay records, excluding only `simulator_wall_time`.
  Fourteen cases ran with full tracing and two request-count cases ran with tracing disabled.
  The [driver](../../scripts/validation/compare_simulation.py) checks output file sets, hashes, decoded values, requested termination, token totals and source identity.
- [Execution tests](../../tests/deployment/test_execution.py) compare the inspected and executed layout for one decode row.
  Two source ranks send four 8,192-byte copies to four feed-forward ranks.
  Mapped prefill/decode with two pipeline stages or two tensor shards transfers exactly 1 MiB per pair and releases both receiver reservations and sender pins.
  A replicated key-value (KV) head on two tensor ranks produces `(16 + 1 + 1) × 128 × 2 = 4,608` bytes per rank per row.
  Moving one of four experts only for decode retains one local copy of each prefill weight.
- [Protocol tests](../../tests/protocol/execution/test_executor.py) check the 7 ms single-block and 10 ms overlapping-block schedules.
  The [DeepSeek and LPX examples](../reference/models.md) produced identical summaries and trace files across the execution module migration.
  A single-step DeepSeek archive written by the reference converted to the same 347,142-byte JSON file with both readers.
- The [serving examples](../guides/serving.md#place-model-operations) and [prefill-only split](../guides/attention-ffn.md) completed all three example requests.
  A wheel installed in a virtual environment and a wheel installed with `pip --target` both ran the bundled `paf.yaml` and `tp8.yaml` deployments.

### Two intentional changes outside the reference matrix

[Compressed prefill](../../tests/test_compressed_af.py) uses the actual phase in its routing snapshot.
For request 0, seed 42, a four-token prefill and maximum context 8, the reference tagged 2,169 events as decode and selected expert 42 for the initial assignment.
The corrected run tagged 2,167 events as prefill and selected expert 43.
Prefill completed at 12.554684 ms of simulated time, compared with 12.543172 ms on the reference.
After one decode step at context 5, the completion times were 20.295611 ms and 20.284100 ms respectively.
The trace phase and expert choice are asserted in `test_split_prefill_decode_and_lease_release`.

[Asynchronous page publication](../../tests/kv/test_transfer_lifecycle.py) follows the half-open run interval.
In `test_cutoff_at_completion_does_not_publish_the_final_page`, two 64-byte pages each take one simulated second to write.
At the 2.0012 s cutoff the reference exposed two pages while the final completion callback was still pending.
The corrected probe sees one page until the callback runs.
Draining at that same timestamp makes both pages visible and releases the remaining references.

## Reproduction

Run from the repository root with the development environment active.
The comparisons used an AMD EPYC 7C13 host with Linux 6.1, Python 3.12.13, SimPy 4.1.2, NumPy 2.5.4, PyArrow 26.0.0, PyYAML 6.0.3 and Pydantic 2.14.1.
The [case definitions](../../scripts/validation/cases.py) set the serving seed to 23 and identify the model, operator backend, cluster and workload.
The `operators` and `compressed` cases use the bundled vLLM data for H100 and B200 respectively.

| Case | Workload and deployment |
| --- | --- |
| `colocated`, `trace` | Single A100 with variable request lengths and a 48-token budget, or two requests with full tracing. |
| `parallel`, `moe` | Tensor, pipeline and data parallelism of two each, or a synchronized mixture of experts with two hot experts. |
| `pd`, `endpoint` | Two prefill workers and six decode workers in [p2d5.json](../../data/clusters/8_a100/p2d5.json), using Mooncake peer transfer or explicit bandwidth limits. |
| `af` | Three Llama 3 8B requests sharing a half-duplex link during decode. |
| `agentx`, `cutoff` | Two replay lanes with warmup and sticky routing, or a 20 ms limit during a handoff. |
| `async`, `hbf`, `store` | A repeated prefix after eviction, with asynchronous restore, HBF offload or embedded Mooncake Store. |
| `operators`, `compressed` | Llama 3 8B on eight H100s, or DeepSeek-V4-Pro on eight B200s with speculative decoding and synchronized routing. |
| `memory32`, `memory512`, `memory5000` | Fixed admission and cache limits with increasing request count. |

The harness records package versions, source and catalog SHA-256 hashes in `inputs.json`, the exact invocation and environment per process in `invocation.json`, and individual observations in `host.json`.
Use a fresh output directory for each comparison.

```bash
mkdir -p tmp
run=$(mktemp -d tmp/architecture.XXXXXX)
mkdir "$run/reference" "$run/candidate"
git archive 37b9110389aaf3cf3223f2a1911610d05827bd45 | tar -x -C "$run/reference"
git archive bab2744d492ca7cae5cec7574648928f34d2ea46 | tar -x -C "$run/candidate"
python scripts/validation/compare_simulation.py \
  --reference "$run/reference" \
  --output "$run/repeat"
python scripts/validation/compare_simulation.py \
  --reference "$run/reference" \
  --candidate "$run/candidate" \
  --output "$run/traces"
python scripts/validation/compare_simulation.py \
  --reference "$run/reference" \
  --candidate "$run/candidate" \
  --output "$run/costs" \
  --pairs 5 \
  --cases colocated parallel pd af moe agentx endpoint cutoff async hbf store \
    operators compressed trace memory32 memory512 memory5000
```

## Host performance

Each revision ran in a fresh process for every observation.
The harness alternated revisions across five pairs after one warmup per revision and ran an independent [instrumented process](../../scripts/validation/probe.py) for event and live-request counts.
Only the `trace` case enabled full tracing for the performance comparison.
Each timing, rate and memory cell reports the median followed by the minimum–maximum range.
Wall time includes process startup, catalog and input loading, simulation and output.
Loop time is the recorded `simulator_wall_time` and includes construction of arriving requests in the new source.
Peak resident set size (RSS) comes from Linux `VmHWM`.
The output rate uses generated tokens per wall second.
The event column counts dispatched SimPy events per completed output token.
A time-limited run contributes only the tokens it produced.

| Case | Revision | Wall ms | Loop ms | Peak RSS MiB | Tokens/s | Events/token |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `colocated` | Base | 710.7 [688.7–715.6] | 3.436 [3.410–3.514] | 57.94 [57.82–57.99] | 28.14 [27.95–29.04] | 2.1500 |
| `colocated` | New | 650.1 [636.9–653.8] | 3.592 [3.517–4.216] | 55.14 [55.03–55.16] | 30.76 [30.59–31.40] | 2.1500 |
| `parallel` | Base | 720.2 [697.6–749.5] | 6.236 [6.130–8.989] | 58.05 [57.88–58.11] | 27.77 [26.68–28.67] | 2.9000 |
| `parallel` | New | 660.5 [643.9–668.5] | 6.348 [6.232–6.370] | 55.31 [55.27–55.46] | 30.28 [29.92–31.06] | 2.9000 |
| `pd` | Base | 706.2 [700.7–771.1] | 3.578 [3.532–3.846] | 58.00 [57.95–58.05] | 28.32 [25.94–28.54] | 3.1000 |
| `pd` | New | 666.4 [644.6–673.4] | 3.681 [3.595–3.734] | 55.31 [55.27–55.39] | 30.01 [29.70–31.03] | 3.1000 |
| `af` | Base | 890.1 [883.2–901.1] | 155.633 [154.820–157.628] | 59.93 [59.79–59.96] | 13.48 [13.32–13.59] | 1079.6667 |
| `af` | New | 903.2 [884.0–909.3] | 157.596 [156.053–159.841] | 59.82 [59.69–59.91] | 13.29 [13.20–13.57] | 1079.6667 |
| `moe` | Base | 755.4 [734.1–1180.9] | 27.261 [26.894–43.529] | 58.34 [58.25–58.45] | 15.89 [10.16–16.35] | 6.0833 |
| `moe` | New | 693.8 [688.9–740.7] | 28.883 [28.522–30.078] | 55.61 [55.49–55.64] | 17.30 [16.20–17.42] | 6.0833 |
| `agentx` | Base | 718.6 [709.7–734.5] | 12.618 [12.411–12.782] | 58.55 [58.53–58.77] | 44.53 [43.57–45.09] | 8.7812 |
| `agentx` | New | 678.2 [674.7–694.5] | 12.708 [12.588–12.900] | 56.46 [56.43–56.66] | 47.18 [46.08–47.43] | 8.7812 |
| `endpoint` | Base | 708.9 [698.2–722.4] | 4.043 [4.008–4.061] | 57.98 [57.97–58.17] | 28.21 [27.69–28.64] | 6.5000 |
| `endpoint` | New | 653.7 [646.8–665.8] | 4.229 [4.169–4.279] | 55.33 [55.23–55.46] | 30.60 [30.04–30.92] | 6.5000 |
| `cutoff` | Base | 721.9 [702.6–724.7] | 2.544 [2.518–2.880] | 56.11 [56.03–56.18] | 1.39 [1.38–1.42] | 38.0000 |
| `cutoff` | New | 687.7 [675.9–698.6] | 2.696 [2.640–2.773] | 53.92 [53.88–54.03] | 1.45 [1.43–1.48] | 38.0000 |
| `async` | Base | 710.7 [708.9–749.9] | 19.697 [17.930–20.825] | 57.90 [57.74–57.99] | 8.44 [8.00–8.46] | 12.5000 |
| `async` | New | 657.9 [654.2–677.3] | 8.664 [8.452–9.149] | 55.17 [55.11–55.22] | 9.12 [8.86–9.17] | 12.5000 |
| `hbf` | Base | 714.7 [707.6–724.7] | 18.855 [16.903–20.382] | 57.97 [57.80–58.01] | 8.40 [8.28–8.48] | 7.0000 |
| `hbf` | New | 667.2 [647.2–700.0] | 8.271 [7.878–8.668] | 55.29 [55.16–55.38] | 8.99 [8.57–9.27] | 7.0000 |
| `store` | Base | 700.9 [691.7–732.3] | 17.099 [16.927–19.027] | 57.87 [57.82–58.00] | 8.56 [8.19–8.67] | 7.0000 |
| `store` | New | 652.9 [639.1–666.1] | 7.717 [7.467–8.215] | 55.17 [55.12–55.18] | 9.19 [9.01–9.39] | 7.0000 |
| `operators` | Base | 4799.3 [4789.2–4841.3] | 3.146 [3.099–3.386] | 483.05 [482.50–485.21] | 1.67 [1.65–1.67] | 3.6250 |
| `operators` | New | 4784.1 [4741.4–4811.4] | 3.197 [3.122–3.223] | 479.69 [478.57–481.54] | 1.67 [1.66–1.69] | 3.6250 |
| `compressed` | Base | 8482.6 [8459.5–8598.3] | 125.904 [125.786–127.319] | 613.10 [612.90–615.14] | 0.94 [0.93–0.95] | 8.6250 |
| `compressed` | New | 8429.2 [8329.0–8455.1] | 126.269 [125.500–128.085] | 621.62 [619.60–621.71] | 0.95 [0.95–0.96] | 8.6250 |
| `trace` | Base | 798.7 [784.8–803.1] | 32.244 [31.931–32.350] | 62.54 [62.46–62.64] | 10.02 [9.96–10.19] | 2.7500 |
| `trace` | New | 752.8 [737.8–780.0] | 43.377 [41.228–44.190] | 60.30 [60.21–60.41] | 10.63 [10.26–10.84] | 2.7500 |
| `memory32` | Base | 717.3 [705.6–724.3] | 11.516 [11.492–11.542] | 58.16 [58.12–58.20] | 89.23 [88.36–90.70] | 6.0469 |
| `memory32` | New | 671.1 [660.9–675.4] | 12.382 [12.233–12.988] | 55.09 [55.05–55.23] | 95.37 [94.75–96.83] | 6.0469 |
| `memory512` | Base | 883.6 [866.3–899.7] | 163.542 [162.352–164.350] | 60.13 [60.07–60.23] | 1158.95 [1138.22–1182.10] | 6.0029 |
| `memory512` | New | 826.6 [824.9–840.1] | 173.116 [170.377–179.629] | 55.45 [55.39–55.46] | 1238.80 [1218.86–1241.32] | 6.0029 |
| `memory5000` | Base | 2390.8 [2361.6–2451.0] | 1587.856 [1557.160–1627.563] | 81.64 [81.62–81.84] | 4182.72 [4079.95–4234.45] | 6.0003 |
| `memory5000` | New | 2366.2 [2340.0–2376.3] | 1661.004 [1645.985–1677.901] | 58.74 [58.69–58.91] | 4226.20 [4208.17–4273.50] | 6.0003 |

### Repeat measurements

One mixture-of-experts (`moe`) reference process took 1,180.9 ms, compared with a median of 755.4 ms.
The following independent five-pair run covers that case, prefill/decode (`pd`), attention/FFN (`af`), parallel execution and HBF.
The original samples remain in the table above.
Use `--pairs 5 --cases moe pd af parallel hbf` with a fresh output directory to repeat this subset.

| Case | Revision | Wall ms | Loop ms | Peak RSS MiB | Tokens/s | Events/token |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `parallel` | Base | 720.3 [705.4–725.3] | 6.203 [6.162–6.278] | 58.04 [57.97–58.17] | 27.77 [27.57–28.35] | 2.9000 |
| `parallel` | New | 673.2 [659.3–709.8] | 6.304 [6.212–6.890] | 55.38 [55.30–55.46] | 29.71 [28.18–30.33] | 2.9000 |
| `pd` | Base | 709.0 [704.0–714.2] | 3.569 [3.521–3.624] | 58.04 [57.94–58.11] | 28.21 [28.00–28.41] | 3.1000 |
| `pd` | New | 660.8 [654.4–681.2] | 3.741 [3.713–3.799] | 55.36 [55.32–55.43] | 30.27 [29.36–30.56] | 3.1000 |
| `af` | Base | 878.8 [869.8–892.4] | 155.841 [155.075–157.240] | 59.97 [59.94–60.07] | 13.66 [13.45–13.80] | 1079.6667 |
| `af` | New | 888.4 [885.3–896.1] | 156.419 [156.235–158.173] | 59.75 [59.64–59.88] | 13.51 [13.39–13.55] | 1079.6667 |
| `moe` | Base | 739.6 [728.5–762.2] | 27.192 [26.916–27.831] | 58.39 [58.29–58.49] | 16.22 [15.74–16.47] | 6.0833 |
| `moe` | New | 687.2 [686.1–709.2] | 28.837 [28.523–29.135] | 55.68 [55.67–55.77] | 17.46 [16.92–17.49] | 6.0833 |
| `hbf` | Base | 706.3 [695.1–727.3] | 19.028 [16.979–19.632] | 57.94 [57.87–58.02] | 8.50 [8.25–8.63] | 7.0000 |
| `hbf` | New | 661.6 [649.4–702.3] | 7.909 [7.845–8.109] | 55.20 [55.10–55.38] | 9.07 [8.54–9.24] | 7.0000 |

### Interpreting the differences

All 17 scenarios processed the same number of SimPy events on both revisions.
The `af` loop took 1.96 ms longer in the main run and 0.58 ms longer in the repeat.
A separate import probe observed loading of iteration, submission and admission-window modules inside the initial rank submission.
The new planner and executor preserve the existing synchronization boundaries.

The full-trace loop took 43.377 ms compared with 32.244 ms.
A separate five-pair repeat measured 43.245 and 32.334 ms respectively, with total process times of 759.5 and 810.1 ms.
In two diagnostic runs, Python garbage collection occupied 10.16 and 12.04 ms of the new loop, including a generation-two collection in each run.
The reference spent 0.80 and 0.78 ms in collection during those loops.
This accounts for most of the observed loop difference in the small trace case.
The measurements leave the Python collector enabled with its default thresholds.

The compressed model had the highest peak RSS and the only increase, from 613.10 to 621.62 MiB.
The post-run object count includes 224 bindings, 224 instructions and 165 weight descriptions in the new plan.
These counts identify retained plan state but cannot attribute the whole 8.52 MiB peak difference to those objects.

### Startup and request lifetime

The shared executor snapshot at `796e209` still loaded rank protocols and AgentX support for ordinary requests.
In its five-pair comparison, median process time for `colocated` exceeded the reference by 4.7%.
The new imports load these components only for runs that use them.
A separate import probe on the intermediate implementation measured 1.59 ms for loading batch and forward-shape code on the initial colocated step and 1.47 ms on the initial prefill/decode step.
The final executor imports its batch entry point once and loads the synchronized shapes inside lockstep execution.

An isolated five-pair comparison against `40f08df` measured the effect of creating requests on arrival and replacing completed requests with [compact samples](../../TokenSim/workload/request_time.py).
At 5,000 requests, median peak RSS fell from 83,632 to 63,932 KiB.
Median wall time changed from 2.425 to 2.422 s and median loop time from 1.597 to 1.662 s.
Construction moved into the loop and sample capture adds work at completion.
Both versions processed 60,003 SimPy events.
The isolated snapshot preceded removal of the unused eager request helper.
The main table compares the complete committed implementations.

The memory cases use five uniformly spaced arrivals per simulated second, 16 prompt tokens and two generated tokens per request, a 64 MiB KV budget and one admitted sequence.
The source keeps the validated input rows until their arrival, including any metadata needed to resolve sessions and preserve input order.
The [probe](../../scripts/validation/probe.py) tracks constructed request objects through weak references and counts survivors after garbage collection.
The peak column includes queued and completed requests that still have live references.

| Requests | Peak live requests, base | Peak live requests, new | Retained requests, new | Timing records, new | Pending events, new | Result bytes, new |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 32 | 2 | 1 | 32 | 0 | 14557 |
| 512 | 512 | 2 | 1 | 512 | 0 | 25618 |
| 5000 | 5000 | 2 | 1 | 5000 | 0 | 128855 |

Exact quantiles and per-request arrays still require space proportional to the number of output records.
The separate eight-token full-trace case writes a 1,976,435-byte trace file in addition to its result.
The AgentX replay retains its selected graphs and its own reporting state.
The live-request counts in this table apply to the stated ordinary workload.
Additional runs used the `pd` and `endpoint` cases with 32 and 512 uniform arrivals at five requests per simulated second, two generated tokens, one admitted sequence per worker and a 64 MiB KV budget.
Both transports peaked at three live requests at each size, retained two requests after collection and ended with no pending events.
