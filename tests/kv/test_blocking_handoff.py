"""Blocking P/D connectors keep both page sets pinned through DMA completion."""

from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from tests.support.pd import _MODEL
from tests.test_pd_endpoint_transport import setup_transport
from TokenSim.config.kv_transfer_config import KVTransferConfig
from TokenSim.errors import SimulationStateError
from TokenSim.reporting import get_connector_stats, get_mooncake_stats
from TokenSim.workload.request import Request


class BlockingTransportTest(TestCase):
    def setup_peer(self, name, requests=None, *, capacity=32):
        requests = requests or [Request(1, 17, 2, 16, hash_ids=[9])]
        self.env, self.engine, _ = setup_transport(
            capacity, requests=requests, transfer=KVTransferConfig(kv_connector=name)
        )
        self.source, self.target = self.engine.workers
        self.sender = self.source.scheduler.block_manager
        self.receiver = self.target.scheduler.block_manager
        self.req = requests[0]
        self.probe = Request(8, 17, 2, 16, hash_ids=[9])

    def start_copy(self):
        while not self.target.connector.stats.transfer_count:
            self.env.step()
            self.engine.raise_if_failed()
        self.assertGreater(self.target.connector.stats.transfer_latency, 0)
        self.assertEqual(self.req.owner_worker_ids, {self.source.id})
        self.assertEqual(self.receiver.plan_reuse(self.probe).hit_tokens, 0)
        self.assertFalse(self.target.scheduler.running)
        self.assertEqual(self.sender.get_num_allocated_blocks(), 2)
        self.assertEqual(self.receiver.get_num_allocated_blocks(), 2)

    def assert_released(self):
        self.assertEqual(self.sender.get_num_allocated_blocks(), 0)
        self.assertEqual(self.receiver.get_num_allocated_blocks(), 0)
        self.assertFalse(self.engine.pd_handoff.jobs)
        self.assertEqual(self.target.pending_admissions, 0)

    def test_mooncake_charges_the_physical_copy_once_on_its_placed_path(self):
        self.setup_peer("MooncakeConnector")
        self.env.run()
        self.engine.raise_if_failed()
        stats = get_mooncake_stats(self.engine)
        size = 17 * self.source.cache_config.size_per_token
        self.assertEqual(stats["mooncake_transferred_bytes"], size)
        self.assertAlmostEqual(
            stats["mooncake_p2p_latency"], 8e-6 + size / (50 << 30), places=13
        )
        self.assertEqual(
            get_connector_stats(self.engine)["connector_transfer_bytes"], 2 * size
        )
        connector = self.source.connector
        node_size = connector.placement.topology.levels[0].size
        connector.placement = replace(
            connector.placement, device_index_by_worker={0: 0, 1: node_size}
        )
        plan = connector.build_transfer_plan(
            requests=[self.req],
            source_worker_id=0,
            target_worker_id=1,
            kind="load",
            payload_bytes=size,
            request_block_counts={self.req.id: 2},
        )
        self.assertEqual(plan.extra["topology"], "cross_node")
        self.assertAlmostEqual(plan.latency, 12e-6 + size / (50 << 30), places=13)

    def test_source_stays_pinned_and_only_decode_owns_the_request_after_copy(self):
        for name in ("P2PConnector", "MooncakeConnector"):
            with self.subTest(name=name):
                self.setup_peer(name)
                self.start_copy()
                self.env.run()
                self.engine.raise_if_failed()
                self.assertTrue(self.req.is_done)
                self.assertEqual(self.req.owner_worker_ids, {self.target.id})
                self.assertEqual(self.receiver.plan_reuse(self.probe).hit_tokens, 16)
                self.assert_released()

    def test_cancel_waits_for_wire_completion_without_publishing(self):
        for name in ("P2PConnector", "MooncakeConnector"):
            with self.subTest(name=name):
                self.setup_peer(name)
                self.start_copy()
                started = self.env.now
                ack = self.engine.cancel_requests([self.req])[0]
                self.assertFalse(ack.triggered)
                self.assertEqual(self.sender.get_num_allocated_blocks(), 2)
                self.env.run(until=ack)
                self.engine.raise_if_failed()
                self.assertGreater(self.env.now, started)
                self.assertFalse(self.req.owner_worker_ids)
                self.assertEqual(self.receiver.plan_reuse(self.probe).hit_tokens, 0)
                self.assertEqual(self.sender.plan_reuse(self.probe).hit_tokens, 16)
                self.assert_released()

    def test_plan_or_load_failure_rolls_back_every_member_of_the_batch(self):
        for name in ("P2PConnector", "MooncakeConnector"):
            for method in ("build_transfer_plan", "start_load_kv"):
                with self.subTest(name=name, method=method):
                    batch = [Request(i, 17, 2, 16, hash_ids=[9]) for i in range(2)]
                    self.setup_peer(name, batch, capacity=64)
                    peer = (
                        self.source if method == "build_transfer_plan" else self.target
                    )
                    with patch.object(
                        peer.connector, method, side_effect=ValueError("fault")
                    ):
                        self.env.run()
                    with self.assertRaisesRegex(SimulationStateError, "fault"):
                        self.engine.raise_if_failed()
                    for req in batch:
                        self.assertFalse(req.owner_worker_ids)
                    self.assertEqual(self.receiver.plan_reuse(self.probe).hit_tokens, 0)
                    self.assert_released()

    def test_receiver_rechecks_hit_after_waiting_for_capacity(self):
        self.setup_peer("MooncakeConnector")
        self.receiver.allocate(self.probe)
        self.env.run(until=0.1)
        self.assertFalse(self.target.connector.stats.transfer_count)
        self.assertEqual(self.sender.get_num_allocated_blocks(), 2)
        self.probe.num_computed_tokens = 17
        self.receiver.free(self.probe)
        self.engine.pd_handoff.notify()
        self.env.run()
        self.engine.raise_if_failed()
        self.assertTrue(self.req.is_done)
        self.assertEqual(self.target.connector.stats.transfer_bytes, 4)
        self.assert_released()

    def test_cancel_before_launch_leaves_the_active_copy_untouched(self):
        first, second = [Request(i, 17, 2, 16, hash_ids=[9]) for i in range(2)]
        self.setup_peer("P2PConnector", [first, second], capacity=64)
        self.source.scheduler.max_num_seqs = 1
        with patch.object(self.source, "estimate_transfer_latency", return_value=0.05):
            self.env.run(until=0.01)
            self.assertEqual(len(self.target.pending_handoffs), 1)
            self.assertEqual(self.sender.get_num_allocated_blocks(), 3)
            ack = self.engine.cancel_requests([second])[0]
            self.assertTrue(ack.triggered)
            self.assertFalse(first.is_done)
            self.assertEqual(self.sender.get_num_allocated_blocks(), 2)
            self.env.run()
        self.engine.raise_if_failed()
        self.assertTrue(first.is_done)
        self.assertEqual(self.target.connector.stats.transfer_count, 1)
        self.assert_released()

    def test_mooncake_tops_up_the_earlier_page_of_a_sliding_layer(self):
        model = replace(_MODEL, num_layers=2, attention_windows=(0, 32))
        first = Request(1, 64, 2, 16, hash_ids=[9, 8, 7, 6])
        with patch("tests.test_pd_endpoint_transport._MODEL", model):
            self.setup_peer("MooncakeConnector", [first], capacity=96)
        plans = []
        build = self.source.connector.build_transfer_plan

        def observe(**kwargs):
            plans.append(build(**kwargs))
            return plans[-1]

        def submit(req):
            req.arrive(self.env)
            self.engine.add_requests([req])
            self.env.run()
            self.engine.raise_if_failed()
            self.assertTrue(req.is_done)

        probe = Request(8, 48, 2, 16, hash_ids=[9, 8, 7])
        with patch.object(self.source.connector, "build_transfer_plan", observe):
            self.env.run()
            self.engine.raise_if_failed()
            # No local rebuild may reuse this shorter history before top-up.
            self.assertEqual(self.receiver.plan_reuse(probe).hit_tokens, 0)
            submit(Request(2, 48, 2, 16, hash_ids=[9, 8, 7]))
            self.assertEqual(self.receiver.plan_reuse(probe).hit_tokens, 48)
            submit(Request(3, 64, 2, 16, hash_ids=[9, 8, 7, 6]))
        # First transfer covers the full layer and [32,64) in the other
        # layer. Top-up covers page 1 ([16,32)), not the last page.
        self.assertEqual([plan.bytes for plan in plans], [(64 + 32) * 4, 16 * 4])
        self.assertEqual(plans[1].keys, [plans[0].keys[1]])
        self.assert_released()
