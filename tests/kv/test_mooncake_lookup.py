"""A pending session save or metadata lookup can defer admission without GPU pins."""

import unittest

from tests.support.kv import client, publish
from TokenSim.errors import ConfigurationError
from TokenSim.workload.request import Request


def request(identifier, chat="chat", *, prefix=0, **options):
    return Request(
        identifier, 80, 1, 16, chat_id=chat, hash_ids=[prefix, 1, 2, 3, 4], **options
    )


def enqueue(c, *requests):
    for req in requests:
        req.arrive(c.env)
    c.scheduler.add_requests(requests)


class MooncakeLookupTest(unittest.TestCase):
    def test_session_waiters_yield_to_other_requests_and_can_cancel(self):
        c = client()
        first = publish(c, blocks=2)
        c.env.run()
        publish(c, request_id=1, chat_id="chat")
        follow, cancelled = request(2), request(3)
        self.assertFalse(c.defer_lookup(follow, c.manager.plan_reuse(follow)))
        # The saved suffix is still pinned but its preceding GPU prefix can be lost.
        c.manager._evict(c.manager.cache[(0, first.input_cache_keys[0], 0)])
        for req in (
            request(4, "other"),
            request(5, prefix=9),
            request(6, None),
            request(7, cache_salt="other"),
            request(8, session_key=("other", 0)),
        ):
            self.assertFalse(c.defer_lookup(req, c.manager.plan_reuse(req)))

        other, sibling = request(9, "other", prefix=9), request(10)
        enqueue(c, follow, cancelled, sibling, other)
        self.assertEqual(c.scheduler.schedule()[0], [other])
        self.assertEqual(c.scheduler.waiting, [follow, cancelled, sibling])
        self.assertEqual(c.mooncake_stats.store_miss_count, 1)
        self.assertNotIn(follow.id, c.manager.tables)
        cancelled.request_cancel(c.env)
        c.scheduler.cancel_request(cancelled)
        c.env.run()
        c.scheduler.cancel_request(other)
        c.scheduler.schedule()
        self.assertEqual(list(c.scheduler.loading), [follow.id, sibling.id])
        c.env.run()
        for req in (follow, sibling):
            self.assertEqual(req.external_cached_context_tokens, 64)
        self.assertEqual(c.mooncake_stats.get_count, 2)
        c.manager.validate_conservation()
        c.service.store.validate_drained()

    def test_lookup_rechecks_visibility_and_only_admission_touches_pages(self):
        c = client(lookup_async=True, lookup_latency_us=1000)
        req, cancelled = request(1), request(2)
        enqueue(c, req, cancelled)
        for _ in range(2):
            self.assertEqual(c.scheduler.schedule()[0], [])
            self.assertEqual(c.active_jobs, 2)
        cancelled.request_cancel(c.env)
        c.scheduler.cancel_request(cancelled)
        self.assertEqual(c.active_jobs, 1)
        publish(client(c.env, rank=1))
        c.env.run(until=0.001)
        self.assertTrue(c.pending_io)
        self.assertFalse(c.manager.tables)
        c.env.run()
        order = tuple(c.service.store.lru)
        self.assertEqual(c.probe(req, c.manager.plan_reuse(req))[0], 64)
        self.assertEqual(tuple(c.service.store.lru), order)
        self.assertEqual(c.mooncake_stats.get_count, 0)
        c.scheduler.schedule()
        c.env.run()
        self.assertEqual(req.external_cached_context_tokens, 64)
        self.assertEqual(c.mooncake_stats.get_count, 1)
        self.assertFalse(c.pending_io)
        c.manager.validate_conservation()

    def test_lookup_requires_an_explicit_delay(self):
        c = client(lookup_async=True)
        req = request(1)
        enqueue(c, req)
        self.assertEqual(c.scheduler.schedule()[0], [req])
        for opts in (
            dict(lookup_latency_us=1),
            dict(lookup_async=True, enable_lookup=False),
            dict(lookup_async=True, lookup_latency_us=-1),
        ):
            with self.assertRaises(ConfigurationError):
                client(**opts)
