"""Extract operation telemetry from archived AIPerf server exports."""

import argparse
import csv
import hashlib
import json
import zipfile
from collections import defaultdict
from itertools import chain
from pathlib import Path

import ijson

PREFIX = "metrics.vllm:mooncake_store_operation"
METRICS = {
    "": "calls",
    "_bytes": "bytes",
    "_keys": "keys",
    "_failed_keys": "failed",
    "_time_seconds": "latency",
}
SOURCES = Path(__file__).with_name("sources.json")


def series(stream):
    """Read only the required metric families from a multi-GB JSON export."""
    events = ijson.parse(stream, use_float=True)
    fields = {PREFIX + suffix: field for suffix, field in METRICS.items()}
    phase = None
    for prefix, event, value in events:
        if prefix == "metrics_phase":
            phase = value
        if prefix in fields and event == "start_map":
            if phase != "profiling":
                raise ValueError("Expected profiling telemetry")
            field = fields.pop(prefix)
            metric = next(ijson.items(chain([(prefix, event, value)], events), prefix))
            for item in metric["series"]:
                labels = item["labels"]
                if labels["dynamo_component"] == "prefill":
                    identity = (item["endpoint_url"], tuple(sorted(labels.items())))
                    yield identity, field, item
            if not fields:
                return
    raise ValueError(f"Missing Mooncake metrics {sorted(fields)}")


def extract(stream):
    groups = defaultdict(dict)
    for identity, field, item in series(stream):
        if field in groups[identity]:
            raise ValueError(f"Duplicate {field} series")
        groups[identity][field] = item
    if not groups:
        raise ValueError("No prefill operations in the export")
    for (_, tags), values in groups.items():
        if set(values) != set(METRICS.values()):
            raise ValueError("Incomplete operation counters")
        labels = dict(tags)
        operation = labels["operation"]
        latency = values.pop("latency")
        totals = {k: v["stats"]["total"] for k, v in values.items()}
        stats = latency["stats"]
        if totals["calls"] != stats["count"]:
            raise ValueError("Histogram and counter disagree on total calls")
        windows = []
        single = mismatched = 0
        times = [v["timeslices"] for v in values.values()]
        for hist, *counters in zip(latency["timeslices"], *times, strict=True):
            if any(
                (r["start_ns"], r["end_ns"]) != (hist["start_ns"], hist["end_ns"])
                for r in counters
            ):
                raise ValueError("Operation intervals do not match")
            row = dict(zip(values, (r["total"] for r in counters)))
            single += hist["count"] == 1
            if (
                row["calls"] != hist["count"]
                or row["bytes"] * totals["keys"] != row["keys"] * totals["bytes"]
            ):
                mismatched += 1
                continue
            if (
                hist["count"] > 0
                and hist["sum"] > 0
                and labels["status"] == "ok"
                and not row["failed"]
                and row["keys"] > 0
            ):
                windows.append(
                    (hist["count"], int(row["keys"]), int(row["bytes"]), hist["sum"])
                )
        yield dict(
            engine=labels["engine"],
            operation=operation,
            status=labels["status"],
            seconds=stats["sum"],
            **totals,
            single=single,
            mismatched=mismatched,
            windows=windows,
        )


def process(source, root, output):
    identifier = source["id"]
    archive = root / f"inferencex-{identifier}" / "agentic.zip"
    member = f"conc_{source['concurrency']}/aiperf_artifacts/server_metrics_export"
    with archive.open("rb") as stream:
        if (
            hashlib.file_digest(stream, "sha256").hexdigest()
            != source["archive_sha256"]
        ):
            raise ValueError(f"Archive checksum mismatch for {identifier}")
    with zipfile.ZipFile(archive) as z:
        with z.open(member + ".json") as stream:
            records = list(extract(stream))
    output.mkdir(parents=True, exist_ok=True)
    with (output / f"{identifier}.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("operation", "engine", "calls", "keys", "bytes", "seconds"))
        for result in records:
            windows = result.pop("windows")
            result["selected"] = sum(n == 1 for n, *_ in windows)
            result["matched_calls"] = sum(n for n, *_ in windows)
            for window in windows:
                writer.writerow((result["operation"], result["engine"], *window))
    report = dict(source=source, operations=records)
    (output / f"{identifier}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(identifier, "selected", sum(r["selected"] for r in records), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--id", type=int)
    args = parser.parse_args()
    sources = json.loads(SOURCES.read_text())["runs"]
    if args.id is not None:
        sources = [s for s in sources if s["id"] == args.id]
        if not sources:
            parser.error("Unknown benchmark ID")
    for source in sources:
        process(source, args.root, args.output)


if __name__ == "__main__":
    main()
