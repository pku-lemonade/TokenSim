"""Measured Mooncake calls include transport and use physical slots."""

import random
import unittest
from dataclasses import replace

import simpy

from tests.support.kv import client, layout, publish
from TokenSim.config.kv_transfer_config import KVTransferConfig
from TokenSim.config.paths import default_data_root
from TokenSim.errors import ConfigurationError
from TokenSim.mooncake.config import parse_mooncake_config
from TokenSim.mooncake.profile import OperationProfile
from TokenSim.workload.request import Request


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
