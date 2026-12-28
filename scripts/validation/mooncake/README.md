# Mooncake operation calibration

The [source manifest](sources.json) identifies the InferenceX AgentX runs by benchmark ID, device, concurrency, recipe revision and archive SHA-256.
Install the development extras and place each original archive at `<inputs>/inferencex-<id>/agentic.zip`.
Run the extractor from the repository root.

```bash
python -m scripts.validation.mooncake.extract \
  results/mlsys27/inputs \
  results/mooncake
```

Use `--id 444909` to process one archive.
The extractor streams the profiling section of `conc_<concurrency>/aiperf_artifacts/server_metrics_export.json`.
It matches the time histogram and counters on the endpoint, all series labels and the exact interval boundaries.
The JSON summary retains totals by operation and engine for the covered prefill endpoint.
The CSV records the call count, total keys, bytes and total duration in seconds for each nonempty successful interval.
The histogram count must match the call counter, and the window must reproduce the series-wide ratio of bytes to keys.
A window with exactly one call identifies a batch size and latency pair.
Those pairs favor quieter intervals, and work on other engines can still affect each call.
The export contains no individual request identifiers for these operations.

`save_exists` checks for duplicates before a write.
`save_event_sync` waits for a GPU event and contributes no network bytes.
`save_put` and `load_get` measure batched store calls.
The measured image performs prefix lookup in another process and these operation histograms omit that cost.

## Fit and validate

Run the following commands after extraction.

```bash
python -m scripts.validation.mooncake.fit \
  results/mooncake \
  data/kv_transfer/profiles
python -m scripts.validation.mooncake.evaluate \
  results/mooncake \
  data/kv_transfer/profiles \
  results/mooncake/holdout.csv
```

Install the `plot` extra and run `python -m scripts.validation.mooncake.plot results/mooncake --output results/mooncake` to render both tables as `holdout.png` and `holdout.pdf`.
Omit the input directory to render the checked-in tables.

The fit uses GB200 runs at 32, 64 and 256 lanes and the GB300 run at 384 lanes.
The other three runs supply both validation tables.
The simulator uses the nearest measured concurrency outside the fitted range.
GB200 at 128 lanes interpolates between 64 and 256, GB200 at 384 uses 256, and GB300 at 512 uses 384.

### Mean service time

The default profiled mode (`profile_mode: "mean"`) uses the aligned intervals, including windows with multiple calls.
For an interval with `n` calls, `k` keys and `s` seconds, the fit regresses `s / n` on `k / n` with weight `n`.
It bounds the slope so that fixed and per-key costs stay nonnegative and the fitted total equals the observed duration.
Each `mean_us` pair stores the fixed cost per call and the cost per key in microseconds.
These costs include contention at the observed concurrency.
The fit uses 36,935 reads, 237,187 writes and 255,468 duplicate checks.

The [mean table](means.csv) compares against all successful calls in each held-out run, including intervals where counters disagree at a sample boundary.
The affine model predicts the sum from the aggregate number of calls and keys, so the comparison requires no reconstruction of individual batch sizes.
The table also shows how the single-call subset differs from the population.
For example, GB300 at 512 lanes has 153,658 writes with a mean batch size of 5.37 keys.
The 41 single-call observations average 8.10 keys.
Averaging absolute percentage errors equally over the three runs gives 11.30% for reads, 12.38% for writes and 6.32% for duplicate checks.
Errors at 512 GB300 lanes reach 23.39% for reads and 24.05% for writes.

### Sampled latency distributions

The [percentile table](holdout.csv) covers only single-call windows and evaluates `profile_mode: "sample"`.
Each operation has separate power-of-two key-count bins, merged to at least 32 observations.
Each row stores the median key count and empirical latency quantiles in microseconds.
The runtime interpolates quantiles linearly in concurrency and key count.
Below the smallest key anchor it uses the minimum batch curve.
Above the largest anchor it scales time proportionally to the key count.
The fitted quantity includes the store call and its observed contention.

Validation integrates 100 equally spaced probability midpoints per observed batch size to avoid random draw noise.

### Comparison scope

The host-only comparison charges the device catalog's host latency and transfer time at full utilization, with zero cost for metadata.
The signed percentage error is `100 * (prediction / observation - 1)`.
Both tables use observed batch sizes or totals at one prefill endpoint.
They do not establish request latency or system throughput accuracy.

At 128 and 384 GB200 lanes the absolute read median errors are 1.70% and 9.29%, with 90th percentile errors of 0.69% and 1.66%.
At 512 GB300 lanes the read distribution is underestimated by about 24% at both percentiles.
The write 90th percentile is overestimated in every held-out run, including the GB300 run with just 41 eligible writes.
Keep the profiles opt-in for these workloads and check the full table before using them for capacity or deployment decisions.

## CPU integration replay

Use the [pinned WEKA AgentX data](../../../docs/guides/workloads.md) or a subset containing the complete tree `bbdcb12440a7ab3496b9fac8b5f9824b1672`.
The driver checks the SHA-256 of its canonical JSON and writes all generated inputs and run logs to the output directory.
From the repository root, run the following command.

```bash
python -m scripts.validation.mooncake.replay \
  dataset/agentx/traces.jsonl \
  results/mooncake/replay
```

The [replay table](replay.csv) reports a simulated parent and child conversation with 21 requests and 818,752 input tokens.
The run uses a single arrival, no warmup, a 1,200-second issue window and seed 0.
Eight GB200 workers run synchronous data and expert parallelism across two four-worker nodes.
Each contributes 140 GiB of embedded memory and reserves 4 GiB for the Mooncake client.
Tiered cases use 128 MiB of L2 per rank including 32 MiB of staging to exercise eviction.
The driver checks the token sources on each request, client count, placement and final transfer ownership.
`cpu_hit_tokens` includes restoration from either L2 or L3.
`network_bytes` counts traffic between nodes in both directions.
The profiled run leaves this field empty because a measured call already accounts for transport.
`drain_ms` measures the interval from the shared workload boundary to the last client's completed tail write.
In the writeback case the eight clients finish in 1.414 ms, with 1,215,283,200 bytes committed to L3 over the entire simulation.

The direct analytical and mean-profile runs restore 340,480 tokens and transfer the same 1,726 read slots and 976 write slots.
The single lane selects the lowest available GB200 cost curve at 32 lanes.
The run checks integration outside the measured concurrency range.
Several compute operations use analytical estimates where operator tables lack the required shapes.

Write-through and write-around make completed objects visible to other ranks through L3.
In this tree, round-robin writeback keeps parts of the reusable prefix in private L2 until later flushes and rejects 50 L2 writes.
The shared store serves no reads during that replay even though it contains 989 slots after drain.
Changing only the router to session affinity with writeback shifts 340,480 additional tokens to GPU hits.
This comparison concerns one tree at the stated capacity and routing settings.
