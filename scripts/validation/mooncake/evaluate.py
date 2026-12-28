"""Compare simulated and measured call distributions on held-out runs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from TokenSim.hardware import HardwareContext
from TokenSim.mooncake.profile import OPERATIONS, OperationProfile

from .extract import SOURCES
from .fit import samples


def evaluate(source, inputs, profiles, hardware):
    device = source["device"]
    host = hardware.link(hardware.device(device).host_link)
    profile = OperationProfile.load(
        profiles / f"inferencex-{device}.json", source["concurrency"]
    )
    if source["id"] in profile.sources:
        raise ValueError("A fitting run cannot be used for holdout validation")
    data = samples(inputs, source)
    for op in OPERATIONS:
        calls = data[op]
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
        prior = [
            (
                host.latency_us * 1e-6 + size / host.bandwidth_per_direction_bytes_per_s
                if size
                else 0
            )
            for _, size, _ in calls
        ]
        for pct in (50, 90):
            real, sim, baseline = (
                np.percentile(values, pct) * 1000
                for values in (observed, estimates, prior)
            )
            yield dict(
                id=source["id"],
                device=device,
                concurrency=source["concurrency"],
                operation=op,
                windows=len(calls),
                percentile=pct,
                measured_ms=round(real, 6),
                host_only_ms=round(baseline, 6),
                predicted_ms=round(sim, 6),
                error_pct=round(100 * (sim / real - 1), 3),
                host_only_error_pct=round(100 * (baseline / real - 1), 3),
            )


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
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
