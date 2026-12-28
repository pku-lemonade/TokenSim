"""Pinned GPU and store pages at submission, cancellation and the run cutoff."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tests.test_uniform_async_store import setup
from TokenSim.errors import SimulationStateError
from TokenSim.execution.lifecycle import run_simulation
from TokenSim.storage import IOCost
from TokenSim.workload.request import Request


class TransferLifecycleTest(unittest.TestCase):
    def destination(self):
        env, engine, _ = setup()
        env.run()
        engine.raise_if_failed()
        connector = engine.workers[1].connector
        req = Request(7, 48, 1, 16, hash_ids=[1, 2, 3])
        plan = connector.manager.plan_reuse(req)
        boundary, keys = connector.probe(req, plan)
        self.assertEqual(boundary, 32)
        connector.manager.allocate(req)
        return connector, req, keys

    def assert_released(self, connector):
        self.assertFalse(connector.manager.transfer_references)
        self.assertFalse(connector.loads)
        self.assertFalse(connector.scheduler.loading)
        self.assertEqual(connector.write_jobs, 0)
        connector.store.validate()

    def test_cancel_after_submission_keeps_both_pins_until_completion(self):
        c, req, keys = self.destination()
        handle = c.begin_load(req, 32, keys)
        with self.assertRaisesRegex(SimulationStateError, "already has a KV load"):
            c.begin_load(req, 32, keys)
        end = c.env.now + 2
        c.env.run(until=c.env.now + 0.1)
        self.assertTrue(handle.cancel())
        self.assertFalse(handle.cancel())
        c.env.run(until=end)
        self.assertFalse(handle.completion.triggered)
        self.assertEqual(len(c.state.read_pins), 2)
        self.assertEqual(len(c.manager.transfer_references), 2)
        c.env.run(until=handle.completion)
        self.assertEqual(c.env.now, end)
        self.assertEqual(c.manager.get_num_allocated_blocks(), 0)
        self.assertEqual(c.manager.plan_reuse(req).hit_tokens, 0)
        self.assert_released(c)

    def test_stale_probe_releases_all_previous_source_pins(self):
        c, req, keys = self.destination()
        missing_key = c._keys_for_request(req)[2]
        with self.assertRaisesRegex(SimulationStateError, "ready resident"):
            c.begin_load(req, 32, (keys[0], missing_key))
        self.assertEqual(c.manager.get_num_allocated_blocks(), 0)
        self.assertNotIn(keys[0].to_string(), c.service.store.offload._protected_until)
        self.assert_released(c)

    def test_second_gpu_acquisition_fails_during_read_or_write(self):
        for kind in ("read", "write"):
            with self.subTest(kind=kind):
                c, req, keys = self.destination()
                allocator = c.manager.gpu_allocator
                acquire = allocator.acquire
                blocks = c.manager.block_table.get_blocks(req.id)[:2]

                def fail_second(block):
                    if block is blocks[1]:
                        raise RuntimeError("failed pin")
                    acquire(block)

                with (
                    patch.object(allocator, "acquire", fail_second),
                    self.assertRaisesRegex(RuntimeError, "failed pin"),
                ):
                    if kind == "read":
                        c.begin_load(req, 32, keys)
                    else:
                        new = Request(8, 32, 1, 16, hash_ids=[8, 9])
                        c.queue_save(
                            c._keys_for_request(new), blocks, declared_wait=True
                        )
                if kind == "write":
                    c.manager.release_request_blocks(req)
                self.assertEqual(c.manager.get_num_allocated_blocks(), 0)
                self.assert_released(c)

    def test_partial_media_failure_rolls_back_unpublished_objects(self):
        env, engine, _ = setup()
        c = engine.workers[0].connector
        media = c.service.store.offload
        with patch.object(
            media.backend,
            "estimate_io",
            side_effect=[IOCost(1.0), ValueError("bad estimate")],
        ):
            with self.assertRaisesRegex(ValueError, "bad estimate"):
                env.run()
        self.assertEqual(media.used_blocks, 0)
        self.assertFalse(c.service.store.objects)
        self.assertFalse(c.state.queue.events)
        self.assert_released(c)

    def test_cutoff_at_completion_does_not_publish_the_final_page(self):
        env, engine, first = setup()
        c = engine.workers[0].connector
        env.run(until=0.01)
        self.assertIsNotNone(first.completed_at)
        keys = c._keys_for_request(first)
        # Each 64-byte page takes one second. The first page can already
        # be read while the final page still waits for its SimPy callback.
        end = c.service.store.objects[keys[0].to_string()].ready_at + 1
        reason = run_simulation(engine, None, sim_time=end)
        self.assertEqual((reason, env.now), ("sim_time_limit", end))
        self.assertEqual(c.service.store.probe(keys, now=end).hit_blocks, 1)
        self.assertEqual(c.state.queue.backlog_bytes, 128)
        self.assertTrue(c.manager.transfer_references)
        self.assertEqual(run_simulation(engine, None), "completed")
        self.assertEqual(c.service.store.probe(keys, now=end).hit_blocks, 2)
        self.assertEqual(env.now, end)
        self.assert_released(c)

    def test_post_request_drain_adds_transport_and_media_once(self):
        for included in (True, False):
            with self.subTest(included=included):
                env, engine, first = setup(
                    dict(backend_includes_transport=included),
                    fixed_latency_us=100_000,
                    bandwidth_bytes_per_s=128,
                )
                c = engine.workers[0].connector
                replay = SimpleNamespace(
                    cancellation_timeout=10, issue_window_end_at=None
                )
                result = run_simulation(engine, env.timeout(0.01), replay=replay)
                self.assertEqual(result, "completed")
                self.assertLess(first.completed_at, 0.01)
                (event,) = c.state.queue.events
                self.assertEqual(env.now, event["completed_at"])
                self.assertEqual(event["service_seconds"], 2 if included else 3.1)
                self.assertAlmostEqual(
                    event["service_seconds"], c.stats.transfer_latency
                )
                self.assertEqual(c.stats.save_wait_time, 0)
                self.assert_released(c)

    def test_post_request_drain_propagates_the_last_io_failure(self):
        env, engine, _ = setup(dict(save_batch_bytes=64))
        c = engine.workers[0].connector
        replay = SimpleNamespace(cancellation_timeout=10, issue_window_end_at=None)
        with patch.object(
            c.service.store.offload.backend,
            "estimate_io",
            side_effect=[IOCost(1.0), ValueError("bad estimate")],
        ):
            with self.assertRaisesRegex(SimulationStateError, "bad estimate"):
                run_simulation(engine, env.timeout(0.01), replay=replay)
        self.assertEqual(len(c.state.queue.events), 1)
        self.assertEqual(c.service.store.offload.used_blocks, 1)
        self.assert_released(c)
