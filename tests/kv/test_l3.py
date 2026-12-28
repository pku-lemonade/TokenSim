"""Grouped KV recovery and Mooncake service costs."""

import unittest
from dataclasses import replace
from types import SimpleNamespace as NS

import simpy

from tests.support.hardware import make_device, make_hardware, make_model
from tests.support.kv import layout
from TokenSim.config.config import ParallelConfig
from TokenSim.config.kv_transfer_config import KVTransferConfig
from TokenSim.config.paths import default_data_root
from TokenSim.errors import ConfigurationError
from TokenSim.kv_transfer.connectors.factory import KVConnectorFactory
from TokenSim.scheduler.core import LLMPagedAttnScheduler
from TokenSim.scheduler.status import WorkerStatus
from TokenSim.workload.request import Request


def client(env, rank=0, *, geometry=None, device="TestGPU", **options):
    if "backend" in options:
        name = "TieredKVConnector"
    else:
        name = "MooncakeStoreConnector"
        options = (
            dict(cache_layout="grouped", load_async=True, transfer_overlap=True)
            | options
        )
    config = KVTransferConfig(
        kv_connector=name, kv_role="kv_both", kv_connector_extra_config=options
    )
    cache = NS(hybrid_layout=geometry or layout(), num_gpu_blocks=64, model="test")
    c = KVConnectorFactory.create_connector(config, cache)
    worker = NS(
        env=env,
        id=rank,
        network=str(rank),
        nettype="ethernet-test",
        engine=NS(dp_coordinator=None, config=NS(random_seed=42)),
        scheduler=LLMPagedAttnScheduler(rank, cache, connector=c),
        status=WorkerStatus.RUNNING,
        hardware_context=make_hardware(),
        device=make_device(device),
        model_spec=make_model(),
        parallel_config=ParallelConfig(),
        tp_rank=0,
        pp_rank=0,
    )
    c.bind_runtime(worker)
    return c


def request(i, blocks=4, chat=None):
    return Request(i, 16 * blocks, 1, 16, hash_ids=list(range(blocks)), chat_id=chat)


def save(c, req):
    c.manager.allocate(req)
    c.manager.ensure_slots(req, req.prefill_len)
    req.num_computed_tokens = req.prefill_len
    c.manager.free(req)
    c.submit_save()


class L3Test(unittest.TestCase):
    def setUp(self):
        self.env = simpy.Environment()

    def test_writeback_visibility_and_remote_bytes(self):
        pool = dict(mode="embedded", allocation_strategy="local_first")
        writer = client(
            self.env,
            backend="mooncake",
            write_policy="write_back",
            mooncake=dict(pool, global_segment_size=256),
        )
        reader = client(self.env, 1, global_segment_size=1024, **pool)
        save(writer, request(0))
        self.env.run()
        req = request(1)
        plan = reader.manager.plan_reuse(req)
        self.assertEqual(reader.probe(req, plan), (0, ()))
        self.env.run(until=self.env.process(writer.post_workload_drain()))
        # Ten 128-byte slots, two in the writer's local segment.
        self.assertEqual(reader.service.completed["write"], 1280)
        self.assertEqual(reader.service.embedded.remote_bytes["write"], 1024)
        self.assertEqual(reader.probe(req, plan)[0], 48)
        other = client(self.env, 2, tenant_id="other", **pool)
        self.assertEqual(other.probe(req, plan), (0, ()))
        writer.store.validate_drained()

    def test_mooncake_requires_a_complete_store_prefix(self):
        c = client(self.env)
        saved = request(0)
        save(c, saved)
        self.env.run()
        store = c.store
        store.remote.discard(store.lookup((0, saved.input_cache_keys[0], 0)).page)
        req = request(1)
        self.assertEqual(c.probe(req, NS(hit_tokens=16)), (16, ()))
        self.assertEqual(
            c.manager.plan_external_reuse(req, store, local_tokens=16)[0], 48
        )

    def test_session_waiter_yields_to_another_request(self):
        c = client(self.env)
        first = request(0, 2)
        save(c, first)
        self.env.run()
        save(c, request(1, chat="chat"))
        c.manager._evict(c.manager.cache[(0, first.input_cache_keys[0], 0)])
        follow, other = request(2, 5, "chat"), request(3, 5, "other")
        other.hash_ids[0] = 9
        for req in (follow, other):
            req.arrive(self.env)
        c.scheduler.add_requests([follow, other])
        self.assertEqual(c.scheduler.schedule()[0], [other])
        self.assertNotIn(follow.id, c.manager.block_table)
        self.env.run()
        c.scheduler.cancel_request(other)
        c.scheduler.schedule()
        self.env.run()
        self.assertEqual(follow.external_cached_context_tokens, 64)
        c.manager.validate_conservation()

    def test_eagle_resumes_without_a_physical_copy(self):
        shape = layout(eagle=True)
        shape = replace(shape, groups=(replace(shape.full_group, eagle=True),))
        writer, reader = (client(self.env, rank, geometry=shape) for rank in (0, 1))
        save(writer, request(0, 1))
        self.env.run()
        req = request(1, 2)
        req.arrive(self.env)
        reader.scheduler.add_requests([req])
        self.assertEqual(reader.scheduler.schedule()[0], [])
        self.env.run()
        self.assertEqual(reader.scheduler.schedule()[0], [req])
        self.assertEqual((req.num_computed_tokens, reader.read_link.bytes), (16, 0))

    def test_measured_calls_include_transport(self):
        kv = KVTransferConfig.from_file(
            default_data_root() / "kv_transfer/mooncake_store_inferencex_gb200.json"
        )
        opts = dict(kv.kv_connector_extra_config, device="gb200")
        with self.assertRaisesRegex(ConfigurationError, "slot size"):
            client(self.env, **opts)
        shape = replace(layout(), physical_slot_bytes=1228800)
        writer, reader = (
            client(self.env, rank, geometry=shape, **opts) for rank in (0, 1)
        )
        profile = writer.service.profile
        self.assertEqual(profile.sources, (444907, 444909))
        save(writer, request(0))
        self.env.run()
        req = request(1)
        plan = reader.probe(req, reader.manager.plan_reuse(req))
        reader.manager.allocate(req)
        reader.begin_load(req, *plan)
        self.env.run()
        expected = (
            profile.seconds("save_exists", 10)
            + profile.seconds("save_put", 10)
            + profile.seconds("load_get", 5)
        )
        self.assertAlmostEqual(self.env.now, expected)
        self.assertEqual(writer.write_link.bytes + reader.read_link.bytes, 0)
        self.assertEqual(reader.service.completed, dict(write=12288000, read=6144000))
        reader.service.store.validate_drained()
