"""Physical KV objects, shared L3 capacity and client transfer behavior."""

import unittest
from types import SimpleNamespace as NS

import simpy

from tests.support.hardware import make_device, make_hardware, make_model
from tests.support.kv import layout
from tests.test_serving_core import group, serving_cluster, start, submit
from TokenSim.block.hybrid.manager import HybridKVBlockManager
from TokenSim.config.kv_transfer_config import KVTransferConfig
from TokenSim.errors import ConfigurationError
from TokenSim.kv_transfer.connectors.factory import KVConnectorFactory
from TokenSim.reporting.stats import get_l3_services
from TokenSim.scheduler.status import WorkerStatus
from TokenSim.workload.request import Request


def client(
    env,
    *,
    name="MooncakeStoreConnector",
    node="node0",
    rank=0,
    device="TestGPU",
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
        engine=NS(dp_coordinator=None, config=NS(random_seed=42)),
        scheduler=scheduler,
        hardware_context=make_hardware(),
        device=make_device(device),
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


def publish(connector, blocks=4, *, request_id=0, **metadata):
    m = connector.manager
    size = m.block_size
    r = Request(
        request_id, blocks * size, 1, size, hash_ids=list(range(blocks)), **metadata
    )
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

    def test_analytical_operations_exclude_duplicates_and_expose_rejections(self):
        env = simpy.Environment()
        writer = client(env, global_segment_size=128)
        publish(writer)
        env.run()
        stats = writer.mooncake_stats
        ops = stats.as_dict()["mooncake_operations"]
        self.assertEqual(ops["save_exists"], dict(calls=1, keys=10, bytes=0, seconds=0))
        self.assertEqual(ops["save_put"]["keys"], 1)
        self.assertEqual(ops["save_put"]["bytes"], 128)
        self.assertEqual(ops["save_put"]["seconds"], writer.write_link.service_seconds)
        self.assertEqual(stats.admission_rejection_count, 9)
        replica = client(env, rank=1)
        publish(replica)
        env.run()
        self.assertEqual(replica.mooncake_stats.admission_count, 9)
        self.assertEqual(replica.mooncake_stats.admission_rejection_count, 0)
        disabled = client(env, rank=2, admission_policy="never")
        publish(disabled)
        env.run()
        self.assertEqual(disabled.mooncake_stats.admission_rejection_count, 10)
        self.assertFalse(disabled.mooncake_stats.operations)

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

    def test_l3_results_count_shared_storage_once_and_skip_unrelated_engines(self):
        env = simpy.Environment()
        writer = client(env)
        reader = client(env, rank=1)
        client(env, name="TieredKVConnector", l3_name="other-engine")
        engine = NS(env=env, workers=[NS(connector=c) for c in (writer, reader)])
        publish(writer)
        env.run()
        (snapshot,) = get_l3_services(engine)
        self.assertEqual(snapshot["clients"], 2)
        self.assertEqual(snapshot["provider"], "mooncake")
        self.assertEqual(snapshot["completed_bytes"], dict(write=1280, read=0))
        self.assertEqual(snapshot["storage"]["used_bytes"], 1280)
        self.assertEqual(snapshot["staging_bytes"], 2 << 30)
        self.assertEqual(snapshot["embedded"]["segments"], 2)

    def test_client_geometry_and_contribution_are_checked_for_each_rank(self):
        env = simpy.Environment()
        c = client(env)
        with self.assertRaisesRegex(ConfigurationError, "global_segment_size"):
            client(env, rank=1, global_segment_size=0)
        self.assertEqual(len(c.service.store.segments), 1)
        for connector in ("MooncakeStoreConnector", "UniformAsyncStore"):
            config = KVTransferConfig(
                kv_connector=connector,
                kv_connector_extra_config=dict(
                    cache_layout="grouped", load_async=True, transfer_overlap=True
                ),
            )
            cache = NS(
                block_size=16,
                size_per_token=2,
                model="test",
                hybrid_layout=None,
                parallel_config=NS(pipeline_parallel_size=1),
            )
            with (
                self.subTest(connector=connector),
                self.assertRaisesRegex(ConfigurationError, "uniform KV"),
            ):
                KVConnectorFactory.create_connector(config, cache)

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

    def test_ssd_has_directional_costs_and_accepts_scalar_overrides(self):
        for options, read, write in (
            ({}, 100e-6 + 896 / (7 << 30), 200e-6 + 896 / (3 << 30)),
            (dict(backend_bytes_per_second=896, backend_latency_us=0), 1, 1),
            (
                dict(
                    backend_config=dict(
                        read_bandwidth_bytes_per_s=448,
                        write_bandwidth_bytes_per_s=896,
                        read_latency_us=0,
                        write_latency_us=0,
                    )
                ),
                2,
                1,
            ),
        ):
            with self.subTest(options=options):
                env = simpy.Environment()
                c = client(
                    env,
                    name="TieredKVConnector",
                    backend="ssd",
                    transfer_utilization=1,
                    write_policy="write_around",
                    **options,
                )
                publish(c)
                env.run()
                pages = [c.store.lookup(k[1]) for k in c.service.store.pages]
                env.process(c.service.transfer(c, "read", pages))
                env.run()
                first, second = c.service.queue.events
                self.assertAlmostEqual(first["service_seconds"], write)
                self.assertAlmostEqual(second["service_seconds"], read)
                self.assertEqual(c.service.completed, dict(read=896, write=896))
                c.store.validate_drained()

    def test_conflicting_media_controls_are_rejected(self):
        for options in (
            dict(backend="ssd", backend_config={}, backend_latency_us=1),
            dict(backend="ssd", backend_config=dict(capacity_bytes=100)),
            dict(backend="mooncake", backend_config={}),
            dict(backend="mooncake", mooncake=dict(enable_lookup=False)),
            dict(backend="mooncake", mooncake=dict(admission_policy="never")),
        ):
            with self.subTest(options=options), self.assertRaises(ConfigurationError):
                client(simpy.Environment(), name="TieredKVConnector", **options)

    def test_probe_does_not_change_recency_or_count_a_get(self):
        env = simpy.Environment()
        writer = client(env)
        reader = client(env, rank=1)
        publish(writer)
        env.run()
        order = tuple(writer.service.store.lru)
        req = Request(2, 64, 1, 16, hash_ids=list(range(4)))
        plan = reader.manager.plan_reuse(req)
        for _ in range(3):
            boundary, hits = reader.probe(req, plan)
            self.assertEqual(boundary, 48)
        self.assertEqual(tuple(writer.service.store.lru), order)
        self.assertEqual(reader.mooncake_stats.get_count, 0)
        self.assertEqual(reader.mooncake_stats.store_hit_count, 0)
        reader.manager.allocate(req)
        reader.begin_load(req, boundary, hits)
        env.run()
        self.assertEqual(reader.mooncake_stats.get_count, 1)
        self.assertEqual(reader.mooncake_stats.mooncake_memory_hit_tokens, 48)

    def test_grouped_mooncake_requires_its_own_contiguous_prefix(self):
        env = simpy.Environment()
        writer = client(env)
        reader = client(env, rank=1)
        publish(writer)
        env.run()
        pages = writer.service.store
        pages.discard(
            next(page for page in pages.pages.values() if page.key[1][0] == 0)
        )
        req = Request(2, 64, 1, 16, hash_ids=list(range(4)))
        self.assertEqual(reader.probe(req, NS(hit_tokens=16)), (16, ()))
        self.assertEqual(
            reader.manager.plan_external_reuse(req, reader.store, local_tokens=16)[0],
            48,
        )


class UniformLookupTest(unittest.TestCase):
    def store(self):
        return KVConnectorFactory.create_connector(
            KVTransferConfig(
                kv_connector="MooncakeStoreConnector",
                kv_role="kv_both",
                kv_connector_extra_config=dict(
                    memory_capacity_blocks=1, enable_offload=True, ssd_capacity_blocks=8
                ),
            ),
            NS(block_size=16, size_per_token=1, model="test"),
        )

    def test_trim_before_charging_the_read_tier(self):
        for length, disk in ((32, 0), (33, 16)):
            with self.subTest(length=length):
                c = self.store()
                r = Request(0, length, 1, 16, hash_ids=[1, 2])
                c.service.store.put(c._keys_for_request(r))
                c.set_simulation_time(1)
                self.assertEqual(c.get_num_new_matched_tokens(r, 0), 16 + disk)
                meta = c.build_connector_meta(NS(running=[r]))
                c.bind_connector_metadata(meta)
                c.start_load_kv()
                self.assertEqual(c.mooncake_stats.mooncake_memory_hit_tokens, 16)
                self.assertEqual(c.mooncake_stats.mooncake_disk_hit_tokens, disk)
                self.assertEqual(c.mooncake_stats.ssd_read_blocks, disk // 16)

    def test_local_prefix_cannot_fill_a_hole_in_the_store(self):
        c = self.store()
        r = Request(0, 49, 1, 16, hash_ids=[1, 2, 3])
        c.service.store.put(c._keys_for_request(r)[1:])
        c.set_simulation_time(1)
        self.assertEqual(c.get_num_new_matched_tokens(r, 16), 0)

    def test_replica_bytes_consider_unique_heads_and_parallel_host_dma(self):
        for name in ("MooncakeStoreConnector", "UniformAsyncStore"):
            for heads, tp in ((8, 1), (8, 2), (8, 4), (2, 4), (1, 4)):
                with self.subTest(name=name, heads=heads, tp=tp):
                    cluster = serving_cluster(
                        group(tp), parallel={"tensor_parallel_size": tp}, kv_tokens=1024
                    )
                    cluster.kv_transfer = KVTransferConfig(kv_connector=name)
                    engine = start(
                        cluster,
                        model=make_model(num_key_value_heads=heads),
                        block_size=16,
                    )
                    req = Request(1, 32, 2, 16, hash_ids=[1, 2])
                    submit(engine, [req])
                    engine.env.run()
                    engine.raise_if_failed()
                    self.assertTrue(req.is_done)
                    # 32 tokens, four layers, K and V, 16 fp16 elements per head.
                    expected = 32 * 4 * 2 * 16 * 2 * heads
                    c = engine.workers[0].connector
                    self.assertEqual(c.service.store.memory_used_bytes, expected)
                    (snapshot,) = get_l3_services(engine)
                    self.assertEqual(snapshot["storage"]["memory_used_bytes"], expected)
                    self.assertEqual(snapshot["clients"], tp)
                    self.assertEqual(
                        sum(w.connector.stats.bytes for w in engine.workers), expected
                    )
                    link = c.host_link
                    shard = expected / min(tp, heads)
                    self.assertAlmostEqual(
                        c.stats.latency,
                        link.latency_us / 1e6
                        + shard / link.bandwidth_per_direction_bytes_per_s,
                    )
