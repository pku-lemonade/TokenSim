"""Independent requests can proceed while a session awaits reusable pages."""

import unittest

import simpy

from tests.kv.test_l3 import client, publish
from TokenSim.errors import ConfigurationError
from TokenSim.scheduler.core import LLMPagedAttnScheduler
from TokenSim.workload.request import Request


def setup(**options):
    env = simpy.Environment()
    c = client(env, **options)
    c.scheduler = c.worker.scheduler = LLMPagedAttnScheduler(
        0, c.cache_config, connector=c, block_manager=c.manager
    )
    return c


def request(identifier, chat="chat", *, prefix=0, **options):
    return Request(
        identifier, 80, 1, 16, chat_id=chat, hash_ids=[prefix, 1, 2, 3, 4], **options
    )


def enqueue(c, *requests):
    for req in requests:
        req.arrive(c.env)
    c.scheduler.add_requests(requests)


class SessionSaveTest(unittest.TestCase):
    def setUp(self):
        c = self.c = setup()
        # Only the suffix is still pinned. An older local block is reclaimable.
        first = publish(c, blocks=2)
        c.env.run()
        publish(c, request_id=1, chat_id="chat")
        block = c.manager.cache[(0, first.input_cache_keys[0], 0)]
        self.assertEqual(block.ref_count, 0)
        self.cached = request(90)
        self.local_hit = c.manager.plan_reuse(self.cached)
        c.manager._evict(block)

    def test_defer_only_a_matching_session_with_an_extendible_prefix(self):
        c = self.c
        follow = request(2)
        self.assertTrue(c.defer_lookup(follow, c.manager.plan_reuse(follow)))
        self.assertFalse(c.defer_lookup(self.cached, self.local_hit))
        for req in (
            request(3, "other"),
            request(4, prefix=9),
            request(5, None),
            request(6, cache_salt="isolated"),
            request(7, session_key=("other", 0)),
        ):
            self.assertFalse(c.defer_lookup(req, c.manager.plan_reuse(req)))
        c.env.run()
        self.assertFalse(c.saving)

    def test_skipped_requests_keep_order_and_do_not_pin_gpu_destinations(self):
        c = self.c
        first, second, other = request(2), request(3), request(4, "other", prefix=9)
        enqueue(c, first, second, other)
        batch, _ = c.scheduler.schedule()
        self.assertEqual(batch, [other])
        self.assertEqual(c.scheduler.waiting, [first, second])
        self.assertNotIn(first.id, c.manager.tables)
        self.assertFalse(c.scheduler.loading)
        self.assertEqual(c.mooncake_stats.store_miss_count, 1)
        c.env.run()
        c.scheduler.cancel_request(other)
        c.scheduler.schedule()
        self.assertEqual(set(c.scheduler.loading), {first.id, second.id})
        c.env.run()
        self.assertEqual(first.external_cached_context_tokens, 64)
        self.assertEqual(second.external_cached_context_tokens, 64)
        self.assertEqual(c.mooncake_stats.store_hit_count, 2)
        c.manager.validate_conservation()
        c.service.store.validate_drained()

    def test_cancel_waiter_leaves_the_writer_in_control_of_its_pins(self):
        c = self.c
        req = request(2)
        enqueue(c, req)
        c.scheduler.schedule()
        req.request_cancel(c.env)
        self.assertTrue(c.scheduler.cancel_request(req))
        self.assertTrue(c.saving)
        c.env.run()
        self.assertFalse(c.saving or c.scheduler.waiting or c.loads)
        self.assertEqual(c.mooncake_stats.get_count, 0)
        c.manager.validate_conservation()
        c.service.store.validate_drained()


class AsyncLookupTest(unittest.TestCase):
    def test_lookup_waits_without_pins_and_rechecks_visibility_at_completion(self):
        c = setup(lookup_async=True, lookup_latency_us=1000)
        req = request(2)
        enqueue(c, req)
        for _ in range(3):
            self.assertEqual(c.scheduler.schedule()[0], [])
            self.assertEqual(c.active_jobs, 1)
        self.assertFalse(c.manager.tables)
        self.assertFalse(c.mooncake_stats.cache_query_tokens)
        writer = client(c.env, rank=1)
        publish(writer)
        c.env.run(until=0.001)
        self.assertTrue(c.pending_io)
        c.env.run()
        self.assertFalse(c.pending_io)
        c.scheduler.schedule()
        self.assertFalse(c.lookups)
        self.assertEqual(c.active_jobs, 1)
        c.env.run()
        self.assertEqual(req.external_cached_context_tokens, 64)
        self.assertEqual(c.mooncake_stats.get_count, 1)
        self.assertFalse(c.pending_io)
        c.manager.validate_conservation()

    def test_cancel_pending_lookup_detaches_without_a_load(self):
        c = setup(lookup_async=True, lookup_latency_us=2000)
        first, second = request(2), request(3)
        enqueue(c, first, second)
        c.scheduler.schedule()
        self.assertEqual(c.active_jobs, 2)
        first.request_cancel(c.env)
        c.scheduler.cancel_request(first)
        self.assertEqual(c.active_jobs, 1)
        c.env.run()
        self.assertEqual(c.scheduler.schedule()[0], [second])
        self.assertFalse(c.lookups)
        self.assertNotIn(first.id, c.manager.tables)
        self.assertEqual(c.mooncake_stats.store_miss_count, 1)
        self.assertEqual(c.mooncake_stats.get_count, 0)

    def test_unmeasured_or_inapplicable_lookup_latency(self):
        c = setup(lookup_async=True)
        req = request(1)
        enqueue(c, req)
        self.assertEqual(c.scheduler.schedule()[0], [req])
        self.assertFalse(c.pending_io)
        for options in (
            dict(lookup_latency_us=1),
            dict(lookup_async=True, enable_lookup=False),
            dict(lookup_async=True, lookup_latency_us=-1),
        ):
            with self.assertRaises(ConfigurationError):
                setup(**options)
