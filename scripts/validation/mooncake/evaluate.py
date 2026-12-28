"""Compare simulated and measured call distributions on held-out runs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from TokenSim.hardware import HardwareContext
from TokenSim.mooncake.profile import OPERATIONS, OperationProfile

from .extract import SOURCES
from .fit import read_run, singles


def evaluate(source, inputs, profiles, hardware):
    device = source["device"]
    host = hardware.link(hardware.device(device).host_link)
    profile = OperationProfile.load(
        profiles / f"inferencex-{device}.json", source["concurrency"]
    )
    if source["id"] in profile.sources:
        raise ValueError("A fitting run cannot be used for holdout validation")
    data, totals = read_run(inputs, source)
    for op in OPERATIONS:
        calls = singles(data[op])
        groups = [
            row for row in totals if row["operation"] == op and row["status"] == "ok"
        ]
        n = int(sum(row["calls"] for row in groups))
        keys = sum(row["keys"] for row in groups)
        size = sum(row["bytes"] for row in groups)
        duration = sum(row["seconds"] for row in groups)
        if not n or any(row["failed"] for row in groups):
            raise ValueError("Expected successful aggregate counters")
        if size and size != keys * profile.bytes_per_key:
            raise ValueError("Unexpected aggregate slot size")
        labels = dict(
            id=source["id"],
            device=device,
            concurrency=source["concurrency"],
            operation=op,
        )

        def host_seconds(nbytes):
            return (
                host.latency_us / 1e6
                + nbytes / host.bandwidth_per_direction_bytes_per_s
                if nbytes
                else 0
            )

        yield dict(
            **labels,
            calls=n,
            matched_calls=sum(row["matched_calls"] for row in groups),
            single_calls=len(calls),
            mean_keys=round(keys / n, 3),
            single_mean_keys=round(np.mean([k for k, *_ in calls]), 3),
            single_mean_ms=round(np.mean([t for _, _, t in calls]) * 1000, 6),
            **comparison(
                duration / n,
                profile.seconds(op, keys / n),
                host_seconds(size / n),
            ),
        )
        if op != "save_exists" and any(
            size != n * profile.bytes_per_key for n, size, _ in calls
        ):
            raise ValueError(f"Unexpected holdout slot size in {source['id']}")
        # Stratification removes random-seed noise from the predicted distribution.
        estimates = [
            profile.seconds(op, n, (i + 0.5) / 100)
            for n, _, _ in calls
            for i in range(100)
        ]
        observed = [seconds for _, _, seconds in calls]
        prior = [host_seconds(size) for _, size, _ in calls]
        for pct in (50, 90):
            real, sim, baseline = (
                np.percentile(values, pct) for values in (observed, estimates, prior)
            )
            yield dict(
                **labels,
                windows=len(calls),
                percentile=pct,
                **comparison(real, sim, baseline),
            )


def comparison(real, sim, baseline):
    return dict(
        measured_ms=round(1000 * real, 6),
        host_only_ms=round(1000 * baseline, 6),
        predicted_ms=round(1000 * sim, 6),
        error_pct=round(100 * (sim / real - 1), 3),
        host_only_error_pct=round(100 * (baseline / real - 1), 3),
    )


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("profiles", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    hw = HardwareContext.load()
    sources = json.loads(SOURCES.read_text())["runs"]
    rows = [
        row
        for source in sources
        if source["split"] == "holdout"
        for row in evaluate(source, args.inputs, args.profiles, hw)
    ]
    write(args.output, [r for r in rows if "percentile" in r])
    write(
        args.output.with_name("means.csv"), [r for r in rows if "percentile" not in r]
    )


if __name__ == "__main__":
    main()
