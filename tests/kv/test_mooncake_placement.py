"""Embedded segment capacity, physical hops and endpoint sharing."""

import unittest

import simpy

from tests.kv.test_l3 import client, publish
from TokenSim.errors import ConfigurationError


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
            name="TieredKVConnector",
            backend="mooncake",
            mooncake=options,
            write_policy="write_around",
        )
    return client(env, node=node, rank=rank, **options)


class EmbeddedPlacementTest(unittest.TestCase):
    def test_write_spills_to_another_node_after_local_capacity(self):
        for tiered in (False, True):
            with self.subTest(tiered=tiered):
                env = simpy.Environment()
                a = local(env, "a", 256, tiered=tiered)
                b = local(env, "b", 1024, rank=1)
                publish(a)
                env.run()
                self.assertAlmostEqual(env.now, 8 + a.write_link.service_seconds)
                self.assertEqual(a.service.completed["write"], 1280)
                self.assertEqual(
                    b.service.describe()["embedded"],
                    dict(
                        allocation_strategy="local_first",
                        segments=2,
                        nodes=2,
                        network_bytes=dict(read=0, write=1024),
                    ),
                )
                self.assertEqual(
                    [s.used_bytes for s in a.service.store.segments], [256, 1024]
                )
                a.service.store.validate_drained()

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

    def test_one_slot_cannot_be_striped_across_two_smaller_segments(self):
        env = simpy.Environment()
        a = local(env, "a", 96)
        local(env, "b", 96, rank=1)
        self.assertIsNone(a.store.reserve_write((1,), 16))
        self.assertEqual(a.store.used_bytes, 0)
        a.store.remote.validate_drained()

    def test_stable_random_order_and_configuration_consistency(self):
        def nodes(order):
            env = simpy.Environment()
            for node in order:
                c = client(env, node=node)
            with self.assertRaisesRegex(ConfigurationError, "compatible store"):
                local(env, "a")
            return [
                c.store.reserve_write((i,), 16).page.segment.node for i in range(30)
            ]

        locations = nodes("abc")
        self.assertEqual(locations, nodes("cba"))
        self.assertEqual(len(set(locations)), 3)
