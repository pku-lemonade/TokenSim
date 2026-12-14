"""A sampled output token does not prove that a replacement page has KV."""

from types import SimpleNamespace
from unittest import TestCase

import simpy

from TokenSim.scheduler.core import LLMPagedAttnScheduler
from TokenSim.workload.request import Request


class RecomputePublicationTest(TestCase):
    def setUp(self):
        self.env = simpy.Environment()
        self.scheduler = LLMPagedAttnScheduler(
            0,
            SimpleNamespace(
                block_size=16, num_gpu_blocks=3, num_cpu_blocks=0, model="llama-3-8b"
            ),
            max_num_batched_tokens=16,
        )
        self.manager = self.scheduler.block_manager
        self.req = Request(1, 32, 3, 16, hash_ids=[9, 8])
        self.req.arrive(self.env)
        self.probe = Request(2, 32, 2, 16, hash_ids=[9, 8])

    def step(self):
        batch, _ = self.scheduler.schedule()
        self.assertEqual(batch, [self.req])
        self.req.advance(self.env, 0, 1)
        self.scheduler.update(batch)

    def hits(self):
        return self.manager.plan_reuse(self.probe).hit_tokens

    def rebuild(self):
        self.scheduler.add_requests([self.req])
        self.step()
        self.step()
        self.assertEqual(self.hits(), 32)
        self.scheduler.running.clear()
        self.scheduler._preempt(self.req)
        self.manager.reserve_gpu_blocks(3)
        self.manager.release_reserved_blocks()
        self.assertEqual(self.hits(), 0)

    def test_early_commit_does_not_publish_reserved_pages(self):
        self.manager.allocate(self.req)
        for computed, expected in [(0, 0), (15, 0), (16, 16), (31, 16), (32, 32)]:
            self.req.num_computed_tokens = computed
            self.manager.commit_input_cache(self.req)
            self.assertEqual(self.hits(), expected)
            self.assertEqual(self.req.input_cache_committed, computed == 32)

    def test_intermediate_cancellation_preserves_only_completed_pages(self):
        self.rebuild()
        self.step()
        self.assertTrue(self.req.needs_recompute)
        self.assertEqual(self.req.num_computed_tokens, 16)
        self.assertEqual(self.hits(), 16)
        self.req.request_cancel(self.env)
        self.assertTrue(self.scheduler.cancel_request(self.req))
        self.assertEqual(self.hits(), 16)
        self.assertEqual(self.manager.get_num_free_blocks(), 3)

    def test_rebuild_publishes_each_page_when_its_last_token_completes(self):
        self.rebuild()
        self.step()
        self.assertEqual(self.hits(), 16)
        self.step()
        self.assertEqual(self.hits(), 32)
        self.assertTrue(self.req.needs_recompute)
        self.step()
        self.assertFalse(self.req.needs_recompute)
        self.assertEqual(self.hits(), 32)

    def test_decode_native_rebuild_does_not_poison_the_prefill_index(self):
        self.manager.kv_cache_manager.output_prefix_compatible = False
        self.rebuild()
        for _ in range(4):
            self.step()
            self.assertEqual(self.hits(), 0)
        self.assertTrue(self.req.is_done)
        self.assertEqual(self.manager.get_num_free_blocks(), 3)
