"""Fit per-device Mooncake latency distributions from selected profiling windows."""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from TokenSim.mooncake.profile import OPERATIONS, OperationProfile

from .extract import SOURCES

PROBABILITIES = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.85, 0.9, 0.95, 0.99)


def read_run(directory, source):
    report = json.loads((directory / f"{source['id']}.json").read_text())
    if report["source"] != source:
        raise ValueError("Extracted run does not match source manifest")
    rows = defaultdict(list)
    with (directory / f"{source['id']}.csv").open() as f:
        for r in csv.DictReader(f):
            rows[r["operation"]].append(
                (int(r["calls"]), int(r["keys"]), int(r["bytes"]), float(r["seconds"]))
            )
    for op in OPERATIONS:
        counts = [r for r in report["operations"] if r["operation"] == op]
        total = sum(r["matched_calls"] for r in counts)
        if (
            not total
            or total != sum(n for n, *_ in rows[op])
            or sum(r["selected"] for r in counts) != sum(n == 1 for n, *_ in rows[op])
        ):
            raise ValueError(f"Incomplete {op} samples for {source['id']}")
    return rows, report["operations"]


def singles(rows):
    return [(k, size, t) for n, k, size, t in rows if n == 1]


def mean_cost(rows):
    """Fit mean time per call, weighted by calls in each aligned interval."""
    count, keys, _, seconds = np.asarray(rows, dtype=float).T
    x, y = keys / count, seconds * 1e6 / count
    avg_x, avg_y = np.average([x, y], axis=1, weights=count)
    variance = np.dot(count, (x - avg_x) ** 2)
    slope = np.dot(count * (x - avg_x), y - avg_y) / variance if variance > 0 else 0
    # Preserve the observed total while keeping both time components nonnegative.
    slope = min(max(slope, 0), avg_y / avg_x)
    return [round(float(max(0, avg_y - slope * avg_x)), 8), round(float(slope), 8)]


def curve(rows):
    """Merge sparsely populated log-size bins before estimating quantiles."""
    buckets = defaultdict(list)
    for k, _, seconds in rows:
        buckets[k.bit_length()].append((k, seconds * 1e6))
    groups = []
    pending = []
    for bucket in sorted(buckets):
        pending.extend(buckets[bucket])
        if len(pending) >= 32:
            groups.append(pending)
            pending = []
    if pending:
        if not groups:
            raise ValueError("At least 32 samples per operation are required")
        groups[-1].extend(pending)
    result = []
    for group in groups:
        keys, durations = zip(*group)
        qs = np.quantile(durations, PROBABILITIES)
        result.append([float(np.median(keys)), *qs.round(4).tolist()])
    return result


def fit(inputs, sources, device):
    points = []
    sizes = set()
    for src in sorted(sources, key=lambda r: r["concurrency"]):
        if src["device"] != device or src["split"] != "fit":
            continue
        rows, _ = read_run(inputs, src)
        for op in ("load_get", "save_put"):
            sizes.update(b / k for _, k, b, _ in rows[op])
        points.append(
            dict(
                run=src["id"],
                concurrency=src["concurrency"],
                mean_us={op: mean_cost(rows[op]) for op in OPERATIONS},
                curves_us={op: curve(singles(rows[op])) for op in OPERATIONS},
            )
        )
    if len(sizes) != 1 or not next(iter(sizes)).is_integer():
        raise ValueError("Expected one measured slot size per device")
    data = dict(
        schema_version=1,
        device=device,
        bytes_per_key=int(sizes.pop()),
        probabilities=PROBABILITIES,
        points=points,
    )
    OperationProfile.from_dict(data, points[0]["concurrency"])
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("profiles", type=Path)
    args = parser.parse_args()
    args.profiles.mkdir(parents=True, exist_ok=True)
    sources = json.loads(SOURCES.read_text())["runs"]
    for device in sorted({s["device"] for s in sources}):
        data = fit(args.inputs, sources, device)
        path = args.profiles / f"inferencex-{device}.json"
        # Keep each quantile vector on one line in the checked-in profile.
        text = re.sub(
            r"\[[0-9.,e+\s-]+\]",
            lambda m: json.dumps(json.loads(m[0])),
            json.dumps(data, indent=2),
        )
        path.write_text(text + "\n")
        print(path, [p["run"] for p in data["points"]])


if __name__ == "__main__":
    main()
