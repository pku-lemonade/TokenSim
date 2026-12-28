"""Physical KV objects, shared L3 capacity and client transfer behavior."""

import unittest
from types import SimpleNamespace as NS

import simpy

from tests.support.hardware import make_device, make_hardware, make_model
from tests.support.kv import layout
from TokenSim.block.hybrid.manager import HybridKVBlockManager
from TokenSim.config.kv_transfer_config import KVTransferConfig
from TokenSim.errors import ConfigurationError
from TokenSim.kv_transfer.connectors.factory import KVConnectorFactory
from TokenSim.scheduler.status import WorkerStatus
from TokenSim.workload.request import Request


def client(
    env,
    *,
    name="MooncakeStoreConnector",
    node="node0",
    rank=0,
    geometry=None,
    **options,
):
    geometry = geometry or layout()
    manager = HybridKVBlockManager(geometry, 512, "TestModel")
    scheduler = NS(
        block_manager=manager, running=[], waiting=[], loaded_waiting=[], loading={}
    )
    worker = NS(
        id=rank,
        status=WorkerStatus.RUNNING,
        env=env,
        engine=NS(dp_coordinator=None),
        scheduler=scheduler,
        hardware_context=make_hardware(),
        device=make_device(),
        model_spec=make_model(),
        parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1),
        tp_rank=0,
        pp_rank=0,
        network=node,
        nettype="ethernet-test",
    )
    if name == "MooncakeStoreConnector":
        options = dict(
            cache_layout="grouped", load_async=True, transfer_overlap=True, **options
        )
    config = KVTransferConfig(
        kv_connector=name, kv_role="kv_both", kv_connector_extra_config=options
    )
    connector = KVConnectorFactory.create_connector(config, NS(hybrid_layout=geometry))
    connector.bind_runtime(worker)
    return connector


def publish(connector, blocks=4):
    m = connector.manager
    size = m.block_size
    r = Request(0, blocks * size, 1, size, hash_ids=list(range(blocks)))
    m.allocate(r)
    m.ensure_slots(r, r.prefill_len)
    r.num_computed_tokens = r.prefill_len
    m.cache_computed(r)
    m.free(r)
    connector.submit_save()
    return r


class L3PagesTest(unittest.TestCase):
    def test_slot_and_compact_pages_have_identical_payloads(self):
        # Four full pages plus two window pages at each of 32, 48 and 64 tokens.
        for mode, expected in (("slot", 10 * 128), ("compact", 4 * 128 + 6 * 64)):
            with self.subTest(mode=mode):
                env = simpy.Environment()
                c = client(env, page_format=mode)
                publish(c)
                env.run()
                pages = c.service.store.pages.values()
                self.assertEqual(sum(p.payload_bytes for p in pages), 896)
                self.assertEqual(c.service.store.used_bytes, expected)
                self.assertEqual(c.write_link.bytes, expected)
                self.assertEqual(c.stats.transfer_bytes, expected)
                c.service.store.validate_drained()
                c.manager.validate_conservation()

    def test_incompatible_page_formats_cannot_share_a_master(self):
        env = simpy.Environment()
        client(env)
        with self.assertRaisesRegex(ConfigurationError, "compatible store"):
            client(env, page_format="compact")

    def test_tiered_and_direct_clients_share_one_mooncake_namespace(self):
        for policy in ("write_through", "write_around", "write_back"):
            with self.subTest(policy=policy):
                env = simpy.Environment()
                tiered = client(
                    env,
                    name="TieredKVConnector",
                    backend="mooncake",
                    write_policy=policy,
                )
                direct = client(env, mode="standalone-store", rank=1)
                self.assertIs(tiered.service, direct.service)
                publish(tiered)
                env.run()
                if policy == "write_back":
                    self.assertEqual(tiered.service.store.used_bytes, 0)
                    env.process(tiered.post_workload_drain())
                    env.run()
                self.assertEqual(tiered.service.completed["write"], 1280)
                r = Request(9, 64, 1, 16, hash_ids=list(range(4)))
                boundary, hits = direct.probe(r, direct.manager.plan_reuse(r))
                self.assertEqual(boundary, 48)
                direct.manager.allocate(r)
                direct.begin_load(r, boundary, hits)
                env.run()
                self.assertEqual(direct.service.completed["read"], 640)
                self.assertEqual(direct.read_link.bytes, 640)
                self.assertEqual(direct.service.links["read"].bytes, 640)
                self.assertEqual(
                    direct.service.coverage()["l3_unique_payload_bytes"], 896
                )
                tiered.store.validate_drained()

    def test_named_services_and_tenant_isolation(self):
        env = simpy.Environment()
        a, b = [
            client(env, name="TieredKVConnector", l3_name=name) for name in ("a", "b")
        ]
        self.assertIsNot(a.service, b.service)
        with self.assertRaisesRegex(ConfigurationError, "compatible store"):
            client(env, name="TieredKVConnector", l3_name="a", l3_bytes=1000)
        c = client(env, mode="standalone-store")
        d = client(
            env,
            name="TieredKVConnector",
            backend="mooncake",
            mooncake={"tenant_id": "blue"},
        )
        self.assertIs(c.service, d.service)
        self.assertNotEqual(c.store.namespace, d.store.namespace)
        with self.assertRaisesRegex(ConfigurationError, "under mooncake"):
            client(env, name="TieredKVConnector", backend="mooncake", l3_bytes=1024)
