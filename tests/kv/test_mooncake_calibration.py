"""Calibration inputs must preserve operation boundaries and measurement scope."""

import io
import json
import random
import unittest
from dataclasses import replace

import simpy

from scripts.validation.mooncake.evaluate import comparison
from scripts.validation.mooncake.extract import extract
from scripts.validation.mooncake.fit import curve, mean_cost
from scripts.validation.mooncake.records import singles
from tests.support.kv import client, layout, publish
from TokenSim.config.kv_transfer_config import KVTransferConfig
from TokenSim.config.paths import default_data_root
from TokenSim.errors import ConfigurationError
from TokenSim.mooncake.config import parse_mooncake_config
from TokenSim.mooncake.profile import OPERATIONS, OperationProfile
from TokenSim.workload.request import Request


def telemetry():
    labels = dict(
        dynamo_component="prefill", engine="0", operation="load_get", status="ok"
    )
    calls = [1, 2, 1, 1]

    def series(rows, **stats):
        slices = [dict(start_ns=i, end_ns=i + 1, **r) for i, r in enumerate(rows)]
        return dict(
            series=[
                dict(endpoint_url="test", labels=labels, stats=stats, timeslices=slices)
            ]
        )

    name = "vllm:mooncake_store_operation"
    counters = {
        "": calls,
        "_bytes": [128, 64, 192, 0],
        "_keys": [2, 1, 2, 1],
        "_failed_keys": [0, 0, 0, 0],
    }
    metrics = {
        name + suffix: series((dict(total=n) for n in values), total=sum(values))
        for suffix, values in counters.items()
    }
    metrics[name + "_time_seconds"] = series(
        (dict(count=n, sum=0.002 * n) for n in calls), count=5, sum=0.01
    )
    return dict(metrics_phase="profiling", metrics=metrics)


def parse(data):
    return list(extract(io.BytesIO(json.dumps(data).encode())))


class ExtractionTest(unittest.TestCase):
    def test_consistent_windows_keep_their_operation_counts(self):
        (record,) = parse(telemetry())
        self.assertEqual(record["windows"], [(1, 2, 128, 0.002), (2, 1, 64, 0.004)])
        self.assertEqual(singles(record["windows"]), [(2, 128, 0.002)])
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
                concurrency=lanes,
                run=lanes,
                mean_us={k: [lanes, 1] for k in OPERATIONS},
                curves_us={k: rows for k in OPERATIONS},
            )

        data = dict(
            schema_version=1,
            device="gpu",
            bytes_per_key=8,
            probabilities=[0.1, 0.9],
            points=[point(10), point(20)],
        )
        profile = OperationProfile.from_dict(data, 15)
        self.assertAlmostEqual(profile.seconds("load_get", 2), 17e-6)
        median = profile.seconds("load_get", 2, 0.5)
        self.assertEqual(
            comparison(30e-6, median, 15e-6),
            dict(
                measured_ms=0.03,
                predicted_ms=0.045,
                host_only_ms=0.015,
                error_pct=50,
                host_only_error_pct=-50,
            ),
        )
        self.assertAlmostEqual(profile.seconds("save_put", 6, 0.99), 180e-6)
        self.assertEqual(profile.seconds("save_put", 0, 0.1), 0)
        self.assertEqual(OperationProfile.from_dict(data, 10).sources, (10,))
        self.assertEqual(OperationProfile.from_dict(data, 30).sources, (20,))
        data["points"][1]["curves_us"]["save_exists"][1][1] = float("nan")
        with self.assertRaisesRegex(ValueError, "invalid"):
            OperationProfile.from_dict(data, 15)

    def test_mean_fit_conserves_duration_for_multi_call_windows(self):
        # 2 ms per call + 1 ms per key.
        observations = [(1, 1, 8, 0.003), (2, 10, 80, 0.014), (4, 8, 64, 0.016)]
        self.assertEqual(mean_cost(observations), [2000, 1000])
        for rows in (
            [(2, 4, 32, 0.008)],
            [(2, 2, 16, 0.010), (4, 12, 96, 0.002)],
            [(1, 1, 8, 1e-4), (1, 2, 16, 0.01)],
        ):
            fixed, rate = mean_cost(rows)
            self.assertGreaterEqual(min(fixed, rate), 0)
            self.assertAlmostEqual(
                sum(fixed * n + rate * k for n, k, *_ in rows),
                sum(t * 1e6 for *_, t in rows),
            )

    def test_minimum_bin_population_and_sparse_tail(self):
        observations = [(4, 64, 1e-3)] * 32
        with self.assertRaisesRegex(ValueError, "32 samples"):
            curve(observations[:31])
        self.assertEqual(len(curve(observations + [(1024, 16384, 0.1)])), 1)


class ProfiledTransfersTest(unittest.TestCase):
    def test_profile_times_one_batch_per_operation(self):
        kv = KVTransferConfig.from_file(
            default_data_root() / "kv_transfer/mooncake_store_inferencex_gb200.json"
        )
        preset = kv.kv_connector_extra_config
        with self.subTest(mode="mean"):
            self.check_transfer("gb200", preset, (444907, 444909))
        with self.subTest(mode="sample"):
            options = dict(
                preset, operation_profile="inferencex-gb300", profile_mode="sample"
            )
            self.check_transfer("gb300", options, (444888,), sampled=True)

    def check_transfer(self, device, options, runs, sampled=False):
        env = simpy.Environment()
        geometry = replace(layout(), physical_slot_bytes=1228800)
        writer = client(env, device=device, geometry=geometry, **options)
        reader = client(env, rank=1, device=device, geometry=geometry, **options)
        profile = writer.service.profile
        info = writer.service.describe()["profile"]
        self.assertEqual(info["concurrency"], 128)
        self.assertEqual(info["fitted_runs"], runs)
        self.assertEqual(writer.service.capacity_bytes, 280 << 30)

        def expected(worker, op, keys):
            q = random.Random(f"42:{worker}:{op}").random() if sampled else None
            return profile.seconds(op, keys, q)

        publish(writer)
        end = expected(0, "save_exists", 10) + expected(0, "save_put", 10)
        env.run(until=end)
        store = writer.service.store
        self.assertFalse(any(p.ready for p in store.pages.values()))
        env.run()
        self.assertAlmostEqual(env.now, end)
        self.assertEqual(store.used_bytes, 12288000)

        req = Request(1, 64, 1, 16, hash_ids=list(range(4)))
        plan = reader.probe(req, reader.manager.plan_reuse(req))
        reader.manager.allocate(req)
        reader.begin_load(req, *plan)
        env.run()
        self.assertAlmostEqual(env.now, end + expected(1, "load_get", 5))
        stats = writer.mooncake_stats.aggregate(reader.mooncake_stats)
        calls = stats.as_dict()["mooncake_operations"]
        self.assertEqual(calls["load_get"]["bytes"], 6144000)
        self.assertEqual(calls["save_exists"]["keys"], 10)
        self.assertEqual(calls["save_put"]["calls"], 1)
        self.assertEqual(writer.write_link.bytes + reader.read_link.bytes, 0)
        store.validate_drained()

    def test_profile_rejects_duplicate_transport_costs_and_different_slots(self):
        with self.assertRaises(ConfigurationError):
            OperationProfile.load("missing-test-profile", 10)
        opts = dict(operation_profile="inferencex-gb200", profile_concurrency=128)
        with self.assertRaisesRegex(ConfigurationError, "include transport"):
            parse_mooncake_config(
                dict(cache_layout="grouped", bandwidth_bytes_per_s=1000, **opts)
            )
        env = simpy.Environment()
        with self.assertRaisesRegex(ConfigurationError, "slot size"):
            client(env, device="gb200", **opts)
        self.assertFalse(env.l3_services)
        geometry = replace(layout(), physical_slot_bytes=1228800)
        owner = client(env, device="gb200", geometry=geometry, **opts)
        with self.assertRaisesRegex(ConfigurationError, "device"):
            client(env, device="gb300", geometry=geometry, rank=1, **opts)
        self.assertEqual(owner.service.capacity_bytes, 8 << 30)
        self.assertEqual(owner.service.staging_bytes, 1 << 30)
        self.assertEqual(len(owner.service.embedded.segments), 1)
