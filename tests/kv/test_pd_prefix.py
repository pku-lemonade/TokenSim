"""Receiver ownership, valid KV ranges and prompt accounting across P/D."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import simpy

from tests.protocol.support.config import _cluster
from tests.protocol.support.model import _engine
from tests.support.hardware import make_hardware, moe_test_model
from tests.support.pd import _DeterministicBackend
from tests.test_pd_endpoint_transport import setup_transport
from tests.test_serving_domains import cluster
from TokenSim import Deployment, Simulation, Workload
from TokenSim.config.kv_transfer_config import KVTransferConfig
from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.config.simulation import SimulationConfig
from TokenSim.config.workload_config import WorkloadConfig
from TokenSim.hardware import HardwareContext
from TokenSim.kv_transfer.transport.uniform import PDHandoff
from TokenSim.reporting.stats import get_prefix_reuse_stats
from TokenSim.scheduler.core import LLMPagedAttnScheduler
from TokenSim.scheduler.engine import LLMEngine
from TokenSim.workload.request import Request
from TokenSim.workload.request_time import RequestSample
from TokenSim.workload.source import LLMSource


def transfers(engine):
    return [e for e in engine.pd_handoff.events if e["kind"] == "transfer_start"]


def submit(engine, request):
    request.arrive(engine.env)
    engine.add_requests([request])


class ReceiverTest(unittest.TestCase):
    def test_exact_fit_bypasses_an_unreserved_waiter(self):
        req = Request(1, 16, 2, 16)
        env, engine, _ = setup_transport(32, requests=[req])
        env.run(until=0.01)
        target = engine.decode_workers.workers[0].scheduler
        manager = target.block_manager
        self.assertEqual(manager.get_num_free_blocks(), 0)
        self.assertEqual(manager.block_table.get_num_blocks(req.id), 2)
        self.assertEqual(transfers(engine)[0]["bytes"], 16 * 4)
        waiting = Request(2, 16, 1, 16)
        waiting.arrive(env)
        target.add_requests([waiting])
        env.run()
        engine.raise_if_failed()
        self.assertTrue(req.is_done)
        self.assertTrue(waiting.is_done)
        self.assertLess(req.completed_at, waiting.completed_at)
        self.assertEqual(manager.get_num_free_blocks(), 2)

    def run_lockstep(self, transfer):
        candidate = cluster()
        candidate.worker_groups[0].parallel_config = ParallelConfig(
            data_parallel_size=2
        )
        candidate.kv_cache_capacity_tokens_per_dp_rank = 32
        env = simpy.Environment()
        with patch(
            "TokenSim.scheduler.engine.worker.build_latency_backend",
            return_value=_DeterministicBackend(),
        ):
            engine = LLMEngine(
                env,
                transfer,
                moe_test_model(),
                candidate,
                make_hardware(),
                config=SimulationConfig(
                    batching="paged-attn", block_size=16, dp_lockstep=True
                ),
            )
        requests = [Request(i, 16, 4, 16) for i in range(8)]
        env.process(LLMSource(env, engine, requests, 1, "burst"))
        env.run(until=1)
        engine.raise_if_failed()
        self.assertTrue(all(req.is_done for req in requests))
        self.assertFalse(engine.pd_handoff.jobs)
        return engine

    def test_lockstep_decode_releases_capacity_for_the_next_wave(self):
        transfer = KVTransferConfig(
            kv_connector="P2PConnector",
            kv_connector_extra_config={
                "pd_endpoint_limits": dict(
                    send_bytes_per_second=1e9,
                    receive_bytes_per_second=1e9,
                    fabric_bytes_per_second=2e9,
                )
            },
        )
        engine = self.run_lockstep(transfer)
        self.assertGreater(transfers(engine)[4]["time"], transfers(engine)[0]["time"])

    def test_blocking_copy_wakes_each_lockstep_receiver(self):
        engine = self.run_lockstep(KVTransferConfig(kv_connector="P2PConnector"))
        for worker in engine.decode_workers.workers:
            self.assertEqual(worker.connector.stats.transfer_count, 2)
            self.assertEqual(worker.pending_admissions, 0)
            self.assertEqual(
                worker.scheduler.block_manager.get_num_allocated_blocks(), 0
            )

    def test_receiver_rechecks_prefix_when_capacity_returns(self):
        req = Request(1, 32, 2, 16, hash_ids=[11, 22])
        env, engine, _ = setup_transport(48, requests=[req])
        destination = engine.decode_workers.workers[0].scheduler.block_manager
        older = Request(0, 32, 1, 16, hash_ids=[11, 22])
        destination.allocate(older)
        env.run(until=0.01)
        self.assertFalse(transfers(engine))
        older.num_computed_tokens = 32
        destination.free(older)
        engine.pd_handoff.notify()
        env.run()
        engine.raise_if_failed()
        self.assertTrue(req.is_done)
        self.assertEqual(transfers(engine)[0]["receiver_reused_pages"], 2)
        self.assertFalse(engine.pd_handoff.fabric.completed)
        self.assertEqual(destination.get_num_free_blocks(), 3)

    def test_cancel_during_capacity_wait_discards_only_its_prefix_probe(self):
        req = Request(1, 32, 2, 16, hash_ids=[11, 22])
        env, engine, _ = setup_transport(48, requests=[req])
        destination = engine.decode_workers.workers[0].scheduler.block_manager
        occupied = Request(0, 32, 1, 16, hash_ids=[11, 22])
        destination.allocate(occupied)
        env.run(until=0.01)
        self.assertFalse(transfers(engine))
        env.run(until=engine.cancel_requests([req])[0])
        self.assertNotIn(req.id, destination.kv_cache_manager._input_keys_cache)
        self.assertEqual(destination.get_num_allocated_blocks(), 2)
        self.assertEqual(destination.block_table.request_ids(), (occupied.id,))
        self.assertFalse(engine.pd_handoff.jobs)
        self.assertFalse(engine.pd_handoff.report()["pinned_source_pages"])
        destination.release_request_blocks(occupied)

    def test_cancelling_out_of_order_preserves_the_other_dma_buffers(self):
        long, short = Request(0, 48, 2, 16), Request(1, 16, 2, 16)
        env, engine, _ = setup_transport(96, requests=[long, short])
        env.run(until=0.01)
        manager = engine.decode_workers.workers[0].scheduler.block_manager
        retained = manager.block_table.get_blocks(long.id)
        cancelled = manager.block_table.get_blocks(short.id)
        self.assertEqual((len(retained), len(cancelled)), (4, 2))
        env.run(until=engine.cancel_requests([short])[0])
        self.assertFalse(long.is_done)
        self.assertTrue(all(b.ref_count == 1 for b in retained))
        self.assertTrue(all(b.ref_count == 0 for b in cancelled))
        self.assertEqual(engine.pd_handoff.report()["receiver_reserved_pages"], 4)
        env.run()
        engine.raise_if_failed()
        self.assertTrue(long.is_done)
        self.assertEqual(manager.get_num_free_blocks(), 6)

    def test_partial_hit_is_pinned_on_every_replica_shard_until_cancel_ack(self):
        env, engine = _engine(_cluster(a_tp=2, a_dp=1, f_tp=1, f_dp=1, f_ep=1))
        handoff = engine.pd_handoff = PDHandoff(
            engine,
            dict(
                send_bytes_per_second=1e6,
                receive_bytes_per_second=1e6,
                fabric_bytes_per_second=2e6,
            ),
        )
        first = Request(0, 8, 3, 4, hash_ids=[1, 2])
        env.process(LLMSource(env, engine, [first], 1, "burst"))
        env.run()
        engine.raise_if_failed()
        second = Request(1, 8, 3, 4, hash_ids=[1, 3])
        submit(engine, second)
        while len(transfers(engine)) < 2:
            env.step()
        self.assertEqual(
            transfers(engine)[1]["bytes"], transfers(engine)[0]["bytes"] // 2
        )
        manager = engine.decode_workers.workers[0].scheduler.block_manager
        for rank in manager.rank_managers.values():
            blocks = rank.block_table.get_blocks(second.id)
            self.assertEqual([b.ref_count for b in blocks], [1, 1, 1])
            self.assertEqual([b.cached for b in blocks], [True, False, False])
        ack = engine.cancel_requests([second])[0]
        self.assertFalse(ack.triggered)
        env.run()
        engine.raise_if_failed()
        self.assertTrue(ack.triggered)
        self.assertFalse(handoff.jobs)
        probe = Request(2, 8, 3, 4, hash_ids=[1, 3])
        for rank in manager.rank_managers.values():
            self.assertEqual(rank.get_num_allocated_blocks(), 0)
            self.assertEqual(rank.plan_reuse(probe).hit_tokens, 4)

    def test_mapped_payload_uses_missing_valid_tokens_only(self):
        hardware = HardwareContext.load(Path(__file__).resolve().parents[2] / "data")
        dep = Deployment.from_mapping(
            dict(
                hardware=dict(count=2, device="h100_sxm", topology="hgx_h100_8x_ndr"),
                pools=dict(p=dict(devices=[0]), d=dict(devices=[1])),
                placement=dict(default="p", decode="d"),
            )
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.json"
            path.write_text(
                json.dumps(
                    [
                        [32, 2, {"hash_ids": [1, 2]}],
                        [32, 2, {"hash_ids": [1, 2]}],
                        [17, 2, {"hash_ids": [3]}],
                        [17, 2, {"hash_ids": [3]}],
                    ]
                )
            )
            engine = Simulation(
                model=hardware.model("llama-3-8b"),
                deployment=dep,
                hardware=hardware,
                workload=Workload.load(
                    path,
                    format="json_pairs",
                    config=WorkloadConfig(distribution="uniform", qps=1),
                ),
                config=SimulationConfig(
                    batching="paged-attn",
                    block_size=16,
                    kv_cache_memory_bytes=64 << 20,
                    latency_backend_type="analytical",
                ),
                results_path=directory,
            ).execute()
        per_token = 32 * 2 * 8 * 128 * 2
        self.assertEqual(
            [e["bytes"] for e in transfers(engine)],
            [n * per_token for n in (32, 0, 17, 1)],
        )
        self.assertEqual(len(engine.result.pd_transport["network"]["completed"]), 3)

    def test_blocking_peers_charge_only_the_missing_tail(self):
        for name in ("P2PConnector", "MooncakeConnector"):
            with self.subTest(connector=name):
                req = Request(0, 17, 2, 16, hash_ids=[1])
                env, engine, _ = setup_transport(
                    32, requests=[req], transfer=KVTransferConfig(kv_connector=name)
                )
                env.run()
                req2 = Request(1, 17, 2, 16, hash_ids=[1])
                submit(engine, req2)
                env.run()
                engine.raise_if_failed()
                self.assertTrue(req2.is_done)
                for worker in engine.workers:
                    self.assertEqual(
                        worker.connector.stats.transfer_bytes, (17 + 1) * 4
                    )
                    self.assertEqual(worker.connector.stats.transfer_blocks, 2 + 1)
                    self.assertEqual(
                        worker.scheduler.block_manager.get_num_allocated_blocks(), 0
                    )


class PromptStatsTest(unittest.TestCase):
    def test_prefill_hit_rate_does_not_depend_on_decode_replica_count(self):
        for replicas in (1, 2):
            with self.subTest(decode_workers=replicas):
                first, second = [
                    Request(i, 32, 2, 16, hash_ids=[1, 2]) for i in range(2)
                ]
                env, engine, _ = setup_transport(
                    requests=[first], decode_workers=replicas
                )
                env.run()
                submit(engine, second)
                env.run()
                engine.raise_if_failed()
                self.assertEqual(
                    len({e["target"] for e in transfers(engine)}), replicas
                )
                self.assertEqual(
                    engine.workers[0].scheduler.stats["scheduled_context_tokens"], 33
                )
                self.assertEqual(second.prefill_admission_count, 1)
                self.assertEqual(second.reloaded_gpu_tokens, 0)
                stats = get_prefix_reuse_stats([first, second])
                self.assertEqual(stats["prefix_cache_hit_rate"], 0.5)
                self.assertEqual(stats["reuse_hit_tokens"], 32)

    def test_recompute_uses_the_latest_hit_without_changing_original_report(self):
        env = simpy.Environment()
        scheduler = LLMPagedAttnScheduler(
            0,
            SimpleNamespace(
                block_size=16, num_gpu_blocks=4, num_cpu_blocks=0, model="toy"
            ),
        )
        req = Request(0, 32, 2, 16, hash_ids=[1, 2])
        req.arrive(env)
        scheduler.add_requests([req])

        def step():
            batch, _ = scheduler.schedule()
            env.run(until=env.now + 1)
            req.advance(env, 1, 1)
            scheduler.update(batch)

        step()
        expected = get_prefix_reuse_stats([req])
        scheduler.running.clear()
        scheduler._preempt(req)
        step()
        self.assertTrue(req.is_done)
        self.assertEqual(req.reuse_hit_blocks, 2)
        self.assertEqual(req.recomputation_count, 1)
        self.assertEqual(req.recomputed_tokens_total, 1)
        self.assertEqual(req.reloaded_gpu_tokens, 32)
        self.assertEqual(get_prefix_reuse_stats([req]), expected)
        self.assertEqual(get_prefix_reuse_stats([RequestSample.capture(req)]), expected)
