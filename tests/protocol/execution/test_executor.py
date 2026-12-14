"""Af executor."""

from dataclasses import replace
import math
from types import SimpleNamespace
import unittest

import simpy

from TokenSim.execution.executor import Executor
from TokenSim.latency.rank.queries import ServiceEstimate
from TokenSim.config.protocol.domains import DomainCollectiveConfig
from TokenSim.config.cluster_config import ClusterConfig
from TokenSim.errors import ConfigurationError, SimulationStateError
from TokenSim.scheduler.engine import LLMEngine
from TokenSim.moe.config import MoEModelConfig
from TokenSim.scheduler.routing import BalancedLoadWorkerPool, DataParallelWorkerPool
from tests.protocol.support.config import _cluster, _cluster_dict, _load_cluster
from tests.protocol.support.execution import (
    FixedComputeProvider,
    FixedTransferProvider,
    InvalidComputeProvider,
    _executor,
    _requests,
    af_test_resources,
    execution_plan,
)


class ExecutorEndToEndTest(unittest.TestCase):
    def test_complete_and_af_compute_share_a_physical_worker_slot(self):
        values = _cluster_dict()
        values["worker_groups"][0] = {
            "name": "a-pool",
            "capabilities": ["prefill", "af_attention"],
            "hardware": "a-device",
            "num_workers": 1,
            "network": "af-net",
        }
        values["num_workers"] = sum(
            group["num_workers"] for group in values["worker_groups"]
        )
        cluster = ClusterConfig(**values)
        env = simpy.Environment()
        executor = _executor(
            env,
            cluster,
            FixedComputeProvider(0.002, 0.0),
            FixedTransferProvider(0.0, 0.0),
        )
        iteration = executor.submit(0, _requests(env, 1))

        def complete_compute():
            resource = executor.resources.compute_slots[0]
            with resource.request() as request:
                yield request
                yield env.timeout(0.005)

        env.process(complete_compute())
        env.process(executor.run_iteration(iteration))
        env.run()

        a_event = next(
            event for event in executor.trace.events if event.stage == "attention"
        )
        self.assertAlmostEqual(a_event.ready_at, 0.0)
        self.assertAlmostEqual(a_event.start_at, 0.005)
        self.assertAlmostEqual(a_event.queue_duration, 0.005)

    def test_single_block_oracle_is_seven_milliseconds(self):
        cluster = _load_cluster()
        env = simpy.Environment()
        compute = FixedComputeProvider(0.002, 0.003)
        transfer = FixedTransferProvider(0.001, 0.001)
        executor = _executor(env, cluster, compute, transfer)
        iteration = executor.submit(0, _requests(env, 1))

        env.process(executor.run_iteration(iteration))
        env.run()

        self.assertAlmostEqual(iteration.makespan, 0.007)
        events = executor.trace.events_for(iteration.iteration_id)
        self.assertEqual(
            [event.stage or event.operation for event in events],
            [
                "attention",
                "layout",
                "af_a_to_f",
                "dense_ffn",
                "af_f_to_a",
                "residual",
            ],
        )
        self.assertTrue(all(event.queue_duration == 0 for event in events))
        self.assertTrue(
            all(event.source_id.startswith("test-stub:") for event in events)
        )
        self.assertEqual(events[2].payload_bytes, 32)
        self.assertTrue(
            all(
                math.isclose(event.queue_duration, event.start_at - event.ready_at)
                and math.isclose(event.service_duration, event.end_at - event.start_at)
                for event in events
            )
        )
        self.assertEqual(compute.queries[0].phase, "decode")
        self.assertEqual(compute.queries[0].device_type, "a-device")
        self.assertEqual(compute.queries[1].device_type, "a-device")
        self.assertEqual(compute.queries[2].device_type, "f-device")
        self.assertEqual(transfer.queries[0].network, "af-net")
        self.assertEqual(
            [query.operation for query in transfer.queries],
            ["af_a_to_f", "af_f_to_a"],
        )

    def test_two_block_oracle_forms_ten_millisecond_pipeline(self):
        cluster = _load_cluster()
        env = simpy.Environment()
        executor = _executor(
            env,
            cluster,
            FixedComputeProvider(0.002, 0.003),
            FixedTransferProvider(0.001, 0.001),
        )
        iteration = executor.submit(0, _requests(env, 2))

        env.process(executor.run_iteration(iteration))
        env.run()

        self.assertAlmostEqual(iteration.makespan, 0.010)
        events = executor.trace.events_for(iteration.iteration_id)
        block_zero_expert = next(
            event
            for event in events
            if event.block_id == 0 and event.stage == "dense_ffn"
        )
        block_one_a = next(
            event
            for event in events
            if event.block_id == 1 and event.stage == "attention"
        )
        self.assertLess(block_one_a.start_at, block_zero_expert.end_at)
        self.assertEqual(iteration.barrier_wait[1], 0.0)
        self.assertGreater(iteration.barrier_wait[0], 0.0)
        from TokenSim.trace.rank_metrics import summarize_iteration

        summary = summarize_iteration(executor.trace, iteration)
        self.assertAlmostEqual(summary["resource_utilization"]["worker:0"], 4 / 10)
        self.assertAlmostEqual(summary["resource_utilization"]["worker:1"], 6 / 10)

    def test_decode_iterations_contend_on_shared_transfer_resources(self):
        cluster = _load_cluster(attention_workers=2)
        cluster.af.transfer_topology_mode = "flat_link"
        env = simpy.Environment()
        executor = _executor(
            env,
            cluster,
            FixedComputeProvider(0.0, 0.0),
            FixedTransferProvider(0.003, 0.003),
        )
        iterations = [executor.submit(rank, _requests(env, 1)) for rank in (0, 1)]
        for iteration in iterations:
            env.process(executor.run_iteration(iteration))
        env.run()
        sends = [
            event for event in executor.trace.events if event.direction == "a_to_f"
        ]
        self.assertTrue(any(event.queue_duration > 0 for event in sends))
        self.assertEqual({iteration.phase for iteration in iterations}, {"decode"})

    def test_a_and_f_bottlenecks_are_visible_in_queue_time(self):
        queue_totals = {}
        for name, a_duration, f_duration in (
            ("a-slow", 0.004, 0.001),
            ("f-slow", 0.001, 0.004),
        ):
            cluster = _load_cluster()
            env = simpy.Environment()
            executor = _executor(
                env,
                cluster,
                FixedComputeProvider(a_duration, f_duration),
                FixedTransferProvider(0.0, 0.0),
            )
            iteration = executor.submit(0, _requests(env, 3))
            env.process(executor.run_iteration(iteration))
            env.run()
            events = executor.trace.events_for(iteration.iteration_id)
            queue_totals[name] = {
                stage: sum(
                    event.queue_duration for event in events if event.stage == stage
                )
                for stage in ("attention", "router", "dense_ffn")
            }

        self.assertGreater(queue_totals["a-slow"]["attention"], 0)
        self.assertGreater(queue_totals["f-slow"]["dense_ffn"], 0)

    def test_multiple_layers_wait_for_previous_return(self):
        cluster = _load_cluster()
        env = simpy.Environment()
        executor = _executor(
            env,
            cluster,
            FixedComputeProvider(0.002, 0.003),
            FixedTransferProvider(0.001, 0.001),
            layers=2,
        )
        iteration = executor.submit(0, _requests(env, 1))

        env.process(executor.run_iteration(iteration))
        env.run()

        events = executor.trace.events_for(iteration.iteration_id)
        layer_zero_return = next(
            event
            for event in events
            if event.layer_id == 0
            and event.direction == "f_to_a"
            and event.operation == "af_f_to_a"
        )
        layer_one_a = next(
            event
            for event in events
            if event.layer_id == 1 and event.stage == "attention"
        )
        self.assertEqual(layer_one_a.ready_at, layer_zero_return.end_at)
        self.assertAlmostEqual(iteration.makespan, 0.014)

    def test_full_duplex_overlaps_opposite_directions_but_half_does_not(self):
        makespans = {}
        traces = {}
        for duplex in ("full", "half"):
            cluster = _load_cluster(duplex=duplex)
            cluster.af.transfer_topology_mode = "flat_link"
            env = simpy.Environment()
            executor = _executor(
                env,
                cluster,
                FixedComputeProvider(0.001, 0.0),
                FixedTransferProvider(0.003, 0.003),
            )
            iteration = executor.submit(0, _requests(env, 2))
            env.process(executor.run_iteration(iteration))
            env.run()
            makespans[duplex] = iteration.makespan
            traces[duplex] = executor.trace.events_for(iteration.iteration_id)

        full_a_to_f = next(
            event
            for event in traces["full"]
            if event.block_id == 1
            and event.direction == "a_to_f"
            and event.operation == "af_a_to_f"
        )
        full_f_to_a = next(
            event
            for event in traces["full"]
            if event.block_id == 0
            and event.direction == "f_to_a"
            and event.operation == "af_f_to_a"
        )
        self.assertNotEqual(full_a_to_f.resource_id, full_f_to_a.resource_id)
        half_transfers = [
            event for event in traces["half"] if event.event_type == "transfer"
        ]
        service_intervals = sorted(
            (event.start_at, event.end_at) for event in half_transfers
        )
        self.assertTrue(
            all(
                left[1] <= right[0]
                for left, right in zip(service_intervals, service_intervals[1:])
            )
        )
        self.assertGreaterEqual(makespans["half"], makespans["full"])

    def test_invalid_provider_values_fail_with_context_and_release_resources(self):
        for invalid in (-1.0, math.nan, math.inf):
            with self.subTest(invalid=invalid):
                cluster = _load_cluster()
                env = simpy.Environment()
                compute = InvalidComputeProvider(invalid)
                executor = _executor(
                    env,
                    cluster,
                    compute,
                    FixedTransferProvider(0.0, 0.0),
                )
                iteration = executor.submit(0, _requests(env, 2))
                env.process(executor.run_iteration(iteration))

                with self.assertRaisesRegex(
                    SimulationStateError, r"block=[01], layer=0, stage=a"
                ):
                    env.run()

                self.assertEqual(executor.active_iterations, {})
                self.assertTrue(
                    all(
                        resource.count == 0
                        for resource in executor.resources.compute_slots.values()
                    )
                )
                self.assertTrue(
                    all(
                        resource.count == 0
                        for resource in executor.resources.communication_resources.values()
                    )
                )
                executor.compute_provider = FixedComputeProvider(0.0, 0.0)
                recovered = executor.submit(0, _requests(env, 1))
                env.process(executor.run_iteration(recovered))
                env.run()
                self.assertEqual(recovered.makespan, 0.0)

    def test_missing_runtime_dependencies_fail_before_events(self):
        cluster = _load_cluster()
        env = simpy.Environment()
        with self.assertRaisesRegex(ConfigurationError, "compute latency provider"):
            _executor(
                env,
                cluster,
                None,
                FixedTransferProvider(0.0, 0.0),
            )


class AFParallelExecutionOracleTest(unittest.TestCase):
    @staticmethod
    def _moe_request(request_id, *, prefill_tokens=1):
        return SimpleNamespace(
            id=request_id,
            is_prefill=False,
            generation_idx=1,
            scheduled_query_tokens=prefill_tokens,
            prefill_len=prefill_tokens,
            prefill_compute_len=prefill_tokens,
            context_len=prefill_tokens,
            expert_histogram=None,
            kv_owners={},
        )

    @staticmethod
    def _moe_executor(env, compute=None):
        cluster = _cluster()
        cluster = replace(cluster, af=replace(cluster.af, ffn_batch_wait_us=0))
        moe = MoEModelConfig(
            is_moe_model=True, num_experts=4, num_experts_per_tok=1, num_moe_layers=1
        )
        return Executor(
            env,
            cluster,
            cluster.workers(),
            compute or FixedComputeProvider(1.0, 0.1),
            FixedTransferProvider(0.0, 0.0),
            "TestModel",
            "bf16",
            total_layers=1,
            hidden_size=16,
            runtime_plan=execution_plan(cluster),
            moe_config=moe,
            resources=af_test_resources(env, cluster, cluster.workers()),
        )

    def test_worker_pool_dp_placement_and_pinned_owner(self):
        workers = [
            SimpleNamespace(
                id=rank * 2,
                dp_rank=rank,
                scheduler=SimpleNamespace(running=[], waiting=[]),
                workload=lambda: 0.0,
                cpu_workload=lambda: 0.0,
            )
            for rank in range(2)
        ]
        pool = LLMEngine._build_worker_pool(
            SimpleNamespace(), workers, BalancedLoadWorkerPool
        )
        self.assertIsInstance(pool, DataParallelWorkerPool)
        self.assertEqual([pool.schedule().dp_rank for _ in range(4)], [0, 1, 0, 1])

        executor = self._moe_executor(simpy.Environment())
        requests = [self._moe_request(index) for index in range(4)]
        first = executor.submit(0, requests)
        self.assertEqual(
            [b.placement.f_instance for b in first.blocks], ["f0", "f1", "f0", "f1"]
        )
        with self.assertRaisesRegex(
            ConfigurationError, "cannot move.*without KV transfer"
        ):
            executor.submit(2, [requests[0]])
        replay = self._moe_executor(simpy.Environment()).submit(
            0, [self._moe_request(index + 10) for index in range(4)]
        )
        self.assertEqual(
            [b.placement for b in first.blocks], [b.placement for b in replay.blocks]
        )

    def test_dp_replicas_execute_independently_and_missing_fabric_fails(self):
        class SkewCompute:
            def estimate(self, query):
                duration = (
                    (2.0 if query.dp_rank == 0 else 0.1)
                    if query.stage == "attention"
                    else 0.0
                )
                return ServiceEstimate(duration, "skew")

        env = simpy.Environment()
        executor = self._moe_executor(env, compute=SkewCompute())
        slow = executor.submit(0, [self._moe_request(20)])
        fast = executor.submit(2, [self._moe_request(21)])
        env.process(executor.run_iteration(slow))
        env.process(executor.run_iteration(fast))
        env.run()
        self.assertAlmostEqual(slow.makespan, 2.0)
        self.assertAlmostEqual(fast.makespan, 0.1)

        cluster = _cluster()
        cluster.execution_domains["a-domain"].communication_plan.append(
            DomainCollectiveConfig(
                operation="all_reduce",
                after_stage="a_compute",
                participants=(0, 1),
                resource_group="missing-fabric",
            )
        )
        with self.assertRaisesRegex(ConfigurationError, "missing fabric alias"):
            Executor(
                simpy.Environment(),
                cluster,
                cluster.workers(),
                FixedComputeProvider(0.0, 0.0),
                FixedTransferProvider(0.0, 0.0),
                "TestModel",
                "bf16",
                total_layers=1,
                hidden_size=16,
                resources=af_test_resources(
                    simpy.Environment(), cluster, cluster.workers()
                ),
            )
