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
