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
