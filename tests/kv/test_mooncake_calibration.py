"""Calibration inputs must preserve operation boundaries and measurement scope."""

import io
import json
import unittest

from scripts.validation.mooncake.extract import extract
from scripts.validation.mooncake.fit import curve
from TokenSim.errors import ConfigurationError
from TokenSim.mooncake.profile import OPERATIONS, OperationProfile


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


class ProfileTest(unittest.TestCase):
    def test_interpolation_units_and_clamping(self):
        def point(lanes):
            rows = [[1, lanes, lanes * 2], [3, lanes * 3, lanes * 6]]
            return dict(
                concurrency=lanes, run=lanes, curves_us={k: rows for k in OPERATIONS}
            )

        data = dict(
            schema_version=1,
            device="gpu",
            bytes_per_key=8,
            probabilities=[0.1, 0.9],
            points=[point(10), point(20)],
        )
        profile = OperationProfile.from_dict(data, 15)
        self.assertAlmostEqual(profile.seconds("load_get", 2, 0.5), 45e-6)
        self.assertAlmostEqual(profile.seconds("save_put", 6, 0.99), 180e-6)
        self.assertEqual(profile.seconds("save_put", 0, 0.1), 0)
        self.assertEqual(OperationProfile.from_dict(data, 10).sources, (10,))
        self.assertEqual(OperationProfile.from_dict(data, 30).sources, (20,))
        data["points"][1]["curves_us"]["save_exists"][1][1] = float("nan")
        with self.assertRaisesRegex(ValueError, "invalid"):
            OperationProfile.from_dict(data, 15)

    def test_minimum_bin_population_and_sparse_tail(self):
        observations = [(4, 64, 1e-3)] * 32
        with self.assertRaisesRegex(ValueError, "32 samples"):
            curve(observations[:31])
        self.assertEqual(len(curve(observations + [(1024, 16384, 0.1)])), 1)

    def test_bundled_profiles(self):
        for device, expected in (("gb200", (444907, 444909)), ("gb300", (444888,))):
            profile = OperationProfile.load(f"inferencex-{device}", 128)
            self.assertEqual(profile.device, device)
            self.assertEqual(profile.bytes_per_key, 1228800)
            self.assertEqual(profile.sources, expected)
            for op in OPERATIONS:
                self.assertGreater(profile.seconds(op, 10, 0.9), 0)
        with self.assertRaises(ConfigurationError):
            OperationProfile.load("missing-test-profile", 10)
