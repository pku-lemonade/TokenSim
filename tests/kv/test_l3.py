"""Physical KV objects, shared L3 capacity and client transfer behavior."""

import unittest
from dataclasses import replace
from types import SimpleNamespace as NS

import simpy

from tests.support.hardware import make_model
from tests.support.kv import client, layout, publish
from tests.test_serving_core import group, serving_cluster, start, submit
from TokenSim.config.kv_transfer_config import KVTransferConfig
from TokenSim.errors import ConfigurationError
from TokenSim.kv_transfer.connectors.factory import KVConnectorFactory
from TokenSim.reporting.stats import get_l3_services
from TokenSim.workload.request import Request


class L3PagesTest(unittest.TestCase):
    def test_storage_and_dma_agree_on_page_format(self):
        # Four 128-byte full pages and six 64-byte window pages.
        for mode, size in (("slot", 1280), ("compact", 896)):
            with self.subTest(mode=mode):
                c = client(page_format=mode)
                publish(c)
                c.env.run()
                self.assertEqual(c.store.used_bytes, size)
                self.assertEqual(c.write_link.bytes, size)
                self.assertEqual(c.service.coverage()["l3_unique_payload_bytes"], 896)

    def test_deduplication_does_not_count_as_rejection(self):
        env = simpy.Environment()
        for rank, (options, admitted, rejected) in enumerate(
            (
                (dict(global_segment_size=128), 1, 9),
                ({}, 9, 0),
                (dict(admission_policy="never"), 0, 10),
            )
        ):
            c = client(env, rank=rank, **options)
            publish(c)
            env.run()
            stats = c.mooncake_stats
            self.assertEqual(
                (stats.admission_count, stats.admission_rejection_count),
                (admitted, rejected),
            )
            ops = stats.as_dict()["mooncake_operations"]
            if admitted:
                self.assertEqual(ops["save_exists"]["keys"], 10)
                self.assertEqual(ops["save_put"]["bytes"], 128 * admitted)
                self.assertAlmostEqual(
                    ops["save_put"]["seconds"], c.write_link.service_seconds
                )
            else:
                self.assertFalse(ops)

    def test_writeback_visibility_and_tenant_isolation(self):
        writer = client(backend="mooncake", write_policy="write_back")
        reader = client(writer.env, mode="standalone-store", rank=1)
        other = client(writer.env, mode="standalone-store", rank=2, tenant_id="blue")
        req = Request(9, 64, 1, 16, hash_ids=list(range(4)))
        publish(writer)
        writer.env.run()
        plan = reader.manager.plan_reuse(req)
        self.assertEqual(reader.probe(req, plan), (0, ()))
        writer.env.run(until=writer.env.process(writer.post_workload_drain()))
        self.assertEqual(other.probe(req, other.manager.plan_reuse(req)), (0, ()))
        boundary, hits = reader.probe(req, plan)
        self.assertEqual(boundary, 48)
        reader.manager.allocate(req)
        reader.begin_load(req, boundary, hits)
        self.assertEqual(req.cached_prefill_tokens, boundary)
        self.assertEqual(req.prefill_admission_count, 0)
        writer.env.run()
        self.assertEqual(reader.service.completed, dict(write=1280, read=640))
        self.assertEqual(reader.service.links["read"].bytes, 640)
        self.assertEqual(reader.read_link.bytes, 640)
        writer.store.validate_drained()

    def test_eagle_can_resume_with_only_a_private_tail_page(self):
        shape = layout(eagle=True)
        shape = replace(shape, groups=(replace(shape.full_group, eagle=True),))
        writer = client(geometry=shape)
        reader = client(writer.env, rank=1, geometry=shape)
        publish(writer, 1)
        writer.env.run()
        req = Request(1, 32, 1, 16, hash_ids=[0, 1])
        req.arrive(writer.env)
        reader.scheduler.add_requests([req])
        self.assertEqual(reader.scheduler.schedule()[0], [])
        writer.env.run()
        self.assertEqual(reader.read_link.bytes, 0)
        self.assertEqual(reader.scheduler.schedule()[0], [req])
        self.assertEqual(req.num_computed_tokens, 16)

    def test_local_hit_cannot_fill_a_hole_in_a_mooncake_prefix(self):
        writer = client()
        reader = client(writer.env, rank=1)
        saved = publish(writer)
        writer.env.run()
        store = reader.store
        store.remote.discard(store.lookup((0, saved.input_cache_keys[0], 0)).page)
        req = Request(2, 64, 1, 16, hash_ids=list(range(4)))
        self.assertEqual(reader.probe(req, NS(hit_tokens=16)), (16, ()))
        self.assertEqual(
            reader.manager.plan_external_reuse(req, store, local_tokens=16)[0], 48
        )

    def test_conflicting_settings_cannot_change_an_existing_pool(self):
        c = client()
        for options in (
            dict(global_segment_size=0),
            dict(page_format="compact"),
            dict(allocation_strategy="local_first"),
        ):
            with self.subTest(options=options), self.assertRaises(ConfigurationError):
                client(c.env, rank=1, **options)
        self.assertEqual(len(c.service.store.segments), 1)
        client(c.env, backend="dram", l3_name="a")
        with self.assertRaisesRegex(ConfigurationError, "compatible store"):
            client(c.env, backend="dram", l3_name="a", l3_bytes=1000)

    def test_ssd_directional_rates_and_scalar_overrides(self):
        directional = dict(
            read_bandwidth_bytes_per_s=448,
            write_bandwidth_bytes_per_s=896,
            read_latency_us=0,
            write_latency_us=0,
        )
        for options, read, write in (
            ({}, 100e-6 + 896 / (7 << 30), 200e-6 + 896 / (3 << 30)),
            (dict(backend_bytes_per_second=896, backend_latency_us=0), 1, 1),
            (dict(backend_config=directional), 2, 1),
        ):
            with self.subTest(options=options):
                c = client(backend="ssd", transfer_utilization=1, **options)
                page = c.store.reserve_remote((0, "a", 0), 896)
                for kind in ("write", "read"):
                    c.env.run(until=c.env.process(c.service.transfer(c, kind, [page])))
                    if kind == "write":
                        c.store.finish_write(page)
                put, get = c.service.queue.events
                self.assertAlmostEqual(put["service_seconds"], write)
                self.assertAlmostEqual(get["service_seconds"], read)


def local(env, node, capacity=2048, *, rank=0, tiered=False):
    options = dict(
        mode="embedded",
        allocation_strategy="local_first",
        global_segment_size=capacity,
        fixed_latency_us=0,
        bandwidth_bytes_per_s=128,
    )
    if tiered:
        options = dict(
            backend="mooncake",
            mooncake=options,
            write_policy="write_around",
        )
    return client(env, node=node, rank=rank, **options)


class EmbeddedPlacementTest(unittest.TestCase):
    def test_shared_pool_counts_only_the_remote_part_of_a_write(self):
        env = simpy.Environment()
        writer = local(env, "a", 256, tiered=True)
        reader = local(env, "b", 1024, rank=1)
        client(env, backend="dram")  # A different engine shares the clock.
        publish(writer)
        env.run()
        engine = NS(env=env, workers=[writer.worker, reader.worker])
        (pool,) = get_l3_services(engine)
        self.assertEqual(pool["clients"], 2)
        self.assertEqual(pool["storage"]["used_bytes"], 1280)
        self.assertEqual(pool["embedded"]["network_bytes"]["write"], 1024)
        self.assertAlmostEqual(env.now, 8 + writer.write_link.service_seconds)
        writer.store.validate_drained()

    def test_two_clients_reading_one_segment_share_egress_only(self):
        env = simpy.Environment()
        owner = local(env, "a")
        same = local(env, "a", rank=1)
        b = local(env, "b", rank=2)
        c = local(env, "c", rank=3)
        page = owner.store.reserve_write((1,), 16)
        owner.store.finish_write(page)

        def get(reader):
            view = reader.store.lookup((1,))
            reader.store.acquire(view)
            yield from reader.service.transfer(reader, "read", [view])
            reader.store.release(view)
            return env.now

        jobs = [env.process(get(reader)) for reader in (same, b, c)]
        env.run()
        self.assertEqual([p.value for p in jobs], [0, 2, 2])
        self.assertEqual(owner.service.embedded.remote_bytes["read"], 256)
        self.assertEqual(owner.service.completed["read"], 384)
        owner.service.store.validate_drained()

    def test_segment_bytes_released_once_across_abort_and_eviction(self):
        env = simpy.Environment()
        a = local(env, "a", 128)
        b = local(env, "b", 128, rank=1)
        store = a.store
        # A 256-byte object cannot span two 128-byte rank segments.
        self.assertIsNone(store.remote.reserve_write((0,), 256))
        first = store.reserve_write((1,), 16)
        store.finish_write(first)
        store.acquire(first)
        store.acquire(first)
        other = store.reserve_write((2,), 16)
        self.assertEqual(other.page.segment.node, b.store.origin)
        store.abort_write(other)
        second = store.reserve_write((3,), 16)
        self.assertIsNone(store.reserve_write((4,), 16))
        store.release(first)
        store.finish_write(second)
        third = store.reserve_write((4,), 16)
        self.assertIsNone(store.lookup((3,)))
        self.assertEqual(store.lookup((1,)), first)
        store.abort_write(third)
        store.release(first)
        store.remote.validate_drained()
        self.assertEqual(store.used_bytes, 128)

    def test_placement_is_independent_of_registration_order(self):
        def nodes(order):
            env = simpy.Environment()
            for node in order:
                c = client(env, node=node)
            return [
                c.store.reserve_write((i,), 16).page.segment.node for i in range(30)
            ]

        locations = nodes("abc")
        self.assertEqual(locations, nodes("cba"))
        self.assertEqual(len(set(locations)), 3)


class UniformLookupTest(unittest.TestCase):
    def test_uniform_clients_reject_grouped_layout(self):
        cache = NS(
            block_size=16,
            size_per_token=2,
            model="test",
            hybrid_layout=None,
            parallel_config=NS(pipeline_parallel_size=1),
        )
        for name in ("MooncakeStoreConnector", "UniformAsyncStore"):
            kv = KVTransferConfig(
                kv_connector=name,
                kv_connector_extra_config=dict(cache_layout="grouped"),
            )
            with self.assertRaisesRegex(ConfigurationError, "uniform KV"):
                KVConnectorFactory.create_connector(kv, cache)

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
            for heads, tp, aggregate in (
                (8, 1, None),
                (8, 4, None),
                (2, 4, None),
                (2, 4, True),
            ):
                with self.subTest(name=name, heads=heads, tp=tp, aggregate=aggregate):
                    cluster = serving_cluster(
                        group(tp), parallel={"tensor_parallel_size": tp}, kv_tokens=1024
                    )
                    cluster.kv_transfer = KVTransferConfig(
                        kv_connector=name,
                        kv_connector_extra_config=dict(
                            aggregate_tensor_parallel=aggregate
                        ),
                    )
                    engine = start(
                        cluster,
                        model=make_model(num_key_value_heads=heads),
                        block_size=16,
                    )
                    req = Request(1, 32, 2, 16, hash_ids=[1, 2])
                    submit(engine, [req])
                    engine.env.run()
                    engine.raise_if_failed()
                    # 32 tokens, four layers, K and V, 16 fp16 elements per head.
                    # Explicit aggregation also charges the replicated heads.
                    stored_heads = max(tp, heads) if aggregate else heads
                    expected = 32 * 4 * 2 * 16 * 2 * stored_heads
                    c = engine.workers[0].connector
                    (snapshot,) = get_l3_services(engine)
                    self.assertEqual(snapshot["storage"]["memory_used_bytes"], expected)
                    self.assertEqual(snapshot["clients"], tp)
                    self.assertEqual(
                        sum(w.connector.stats.bytes for w in engine.workers), expected
                    )
                    link = c.host_link
                    shard = expected / min(tp, stored_heads)
                    self.assertAlmostEqual(
                        c.stats.latency,
                        link.latency_us / 1e6
                        + shard / link.bandwidth_per_direction_bytes_per_s,
                    )
