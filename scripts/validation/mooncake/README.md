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
The CSV pairs the operation time with its key count and byte count only when a window contains one successful, nonempty call and the histogram and counter agree.
For the fixed-slot layout, the window must reproduce the series-wide ratio of bytes to keys.
Discarding multi-call windows favors quieter intervals.
Concurrent activity on other engines and work already in progress can still affect a selected call.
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

The fit uses GB200 runs at 32, 64 and 256 lanes and the GB300 run at 384 lanes.
The [holdout table](holdout.csv) uses the other three runs.
Each operation has separate power-of-two key-count bins, merged to at least 32 observations.
Each row stores the median key count and empirical latency quantiles in microseconds.
The runtime interpolates quantiles linearly in concurrency and key count and clamps concurrency outside the measured range.
Below the smallest key anchor it uses the minimum batch curve.
Above the largest anchor it scales time proportionally to the key count.
The fitted quantity includes the store call and its observed contention.

Validation integrates 100 equally spaced probability midpoints per observed batch size to avoid random draw noise.
The host-only comparison charges the device catalog's host latency and transfer time at full utilization, with zero cost for metadata.
The signed percentage error is `100 * (prediction / observation - 1)`.
These results condition on the observed batch sizes and cover selected operations at one prefill endpoint.
They do not establish request latency or system throughput accuracy.

At 128 and 384 GB200 lanes the absolute read median errors are 1.70% and 9.29%, with 90th percentile errors of 0.69% and 1.66%.
At 512 GB300 lanes the read distribution is underestimated by about 24% at both percentiles.
The write 90th percentile is overestimated in every held-out run, including the GB300 run with just 41 eligible writes.
Keep the profiles opt-in for these workloads and check the full table before using them for capacity or deployment decisions.
