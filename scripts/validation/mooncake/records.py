"""Read matched measurement windows and write deterministic comparison tables."""

import csv
import json
from collections import defaultdict
from pathlib import Path

from TokenSim.mooncake.profile import OPERATIONS

SOURCES = Path(__file__).with_name("sources.json")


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


def write_table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
