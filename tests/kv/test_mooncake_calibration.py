"""Calibration inputs must preserve operation boundaries and measurement scope."""

import io
import json
import unittest

from scripts.validation.mooncake.extract import extract


def telemetry():
    def series(rows, stats):
        return {
            "series": [
                {
                    "endpoint_url": "test",
                    "labels": {
                        "dynamo_component": "prefill",
                        "engine": "0",
                        "operation": "load_get",
                        "status": "ok",
                    },
                    "stats": stats,
                    "timeslices": [
                        dict(start_ns=i, end_ns=i + 1, **r) for i, r in enumerate(rows)
                    ],
                }
            ]
        }

    metrics = {}
    name = "vllm:mooncake_store_operation"
    for suffix, values in {
        "": [1, 2, 1, 1],
        "_bytes": [128, 64, 192, 0],
        "_keys": [2, 1, 2, 1],
        "_failed_keys": [0, 0, 0, 0],
    }.items():
        metrics[name + suffix] = series(
            [dict(total=n) for n in values], dict(total=sum(values))
        )
    metrics[name + "_time_seconds"] = series(
        [dict(count=n, sum=0.002 * n) for n in (1, 2, 1, 1)], dict(count=5, sum=0.01)
    )
    return {"metrics_phase": "profiling", "metrics": metrics}


def parse(data):
    return list(extract(io.BytesIO(json.dumps(data).encode())))


class ExtractionTest(unittest.TestCase):
    def test_only_consistent_single_operations_survive(self):
        (record,) = parse(telemetry())
        self.assertEqual(record["samples"], [(2, 128, 0.002)])
        self.assertEqual(record["mismatched"], 2)
        self.assertEqual(record["single"], 3)
        self.assertEqual(record["calls"], 5)

    def test_unknown_phase_incomplete_series_and_time_mismatch(self):
        data = telemetry()
        with self.assertRaisesRegex(ValueError, "profiling"):
            parse(dict(data, metrics_phase="warmup"))
        family = data["metrics"]["vllm:mooncake_store_operation_bytes"]
        family["series"][0]["timeslices"][0]["start_ns"] = 5
        with self.assertRaisesRegex(ValueError, "intervals"):
            parse(data)
        family["series"].clear()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            parse(data)
