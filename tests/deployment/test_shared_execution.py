"""Physical reservations, cross-owner service and expert participation."""

from dataclasses import replace

import simpy

from TokenSim import Deployment, compile_plan
from TokenSim.config.kv_transfer_config import KVTransferConfig
from TokenSim.errors import ConfigurationError
from TokenSim.scheduler.engine import LLMEngine
from TokenSim.trace.occupancy import unique_executions, validate_resource_capacity
from TokenSim.workload.request import Request
from .test_execution import ExecutionFixture, ROOT, layout


class PhysicalBudgets(ExecutionFixture):
    def test_gate_and_up_survive_until_activation_has_written_its_output(self):
        for placement, expected in (
            (dict(activation="remote"), 3),
            (dict(down_proj="remote"), 1),
        ):
            dep = layout(dict(default="local", **placement))
            plan = compile_plan(
                self.model,
                dep,
                hardware=self.hardware,
                config=replace(self.config, max_num_batched_tokens=16),
            )
            columns = self.model.intermediate_size * expected
            if expected == 1:
                columns += self.model.hidden_size
            self.assertEqual(plan.budgets[1].workspace, 16 * columns * 2)

    def test_legacy_token_override_cannot_exceed_hardware(self):
        original = Deployment.load(ROOT / "data/clusters/8_h100/tp8.json")
        for field, total in (
            ("kv_cache_capacity_tokens_per_dp_rank", 8192000),
            ("kv_cache_capacity_tokens_total", 8192000),
        ):
            with self.subTest(field=field):
                candidate = Deployment.from_cluster(
                    replace(original.cluster, **{field: total})
                )
                with self.assertRaisesRegex(ConfigurationError, "physical page limit"):
                    compile_plan(self.model, candidate, hardware=self.hardware)

    def test_overlapping_pools_have_one_physical_budget_and_queue(self):
        dep = layout(
            dict(default="p", decode="d"),
            p=dict(devices=[0, 1], tp=2),
            d=dict(devices=[1, 2], tp=2),
        )
        from .test_equivalence import requests

        self.work = requests()
        engine, events = self.simulate(dep)
        plan = engine.plan
        self.assertEqual(set(plan.budgets), {0, 1, 2})
        self.assertEqual(plan.budgets[1].kv_per_token, 2 * plan.budgets[0].kv_per_token)
        shared = [
            plan.cache_configs[w]
            for w in range(4)
            if plan.topology.device_index(w) == 1
        ]
        self.assertEqual(len(shared), 2)
        self.assertLessEqual(
            sum(c.num_gpu_blocks * c.physical_slot_bytes for c in shared),
            plan.budgets[1].available,
        )
        self.assertEqual(
            sum(c.size_per_token for c in shared), plan.budgets[1].kv_per_token
        )
        self.assertLessEqual(
            sum(c.num_gpu_blocks * c.physical_slot_bytes for c in shared),
            self.config.kv_cache_memory_bytes,
        )
        key = f"worker:{plan.worker_ids[1]}"
        services = sorted(
            (e["start_at"], e["end_at"], e["phase"])
            for e in events
            if key in e["resource_ids"]
        )
        self.assertEqual({phase for _, _, phase in services}, {"prefill", "decode"})
        self.assertTrue(all(x[1] <= y[0] for x, y in zip(services, services[1:])))
        self.assertEqual(len(engine.executor.queue.owners), 0)


def remote(wait=20, cap=32, credit=2, tp=1, dp=2):
    return layout(
        dict(default="p", ffn="f"),
        p=dict(devices=list(range(dp)), dp=dp),
        f=dict(
            devices=list(range(dp, dp + tp)),
            tp=tp,
            batching=dict(wait_us=wait, max_tokens=cap, max_inflight=credit),
        ),
    )


class SharedExecution(ExecutionFixture):
    def engine(self, dep, **options):
        config = replace(self.config, **options)
        plan = compile_plan(self.model, dep, hardware=self.hardware, config=config)
        engine = LLMEngine(
            simpy.Environment(),
            KVTransferConfig.default(),
            self.model,
            plan.cluster,
            self.hardware,
            config=config,
            plan=plan,
        )
        if engine.trace_session:
            self.addCleanup(engine.trace_session.close)
        return engine

    @staticmethod
    def issue(engine, requests):
        for r in requests:
            r.arrive(engine.env)
        engine.add_requests(requests)

    def serve(self, engine, sizes=(16, 16), cancel_at=None):
        reqs = [Request(i, n, 1, 16) for i, n in enumerate(sizes)]
        self.issue(engine, reqs)
        if cancel_at:
            engine.env.run(until=cancel_at)
            engine.cancel_requests([reqs[0]])
        engine.env.run()
        engine.raise_if_failed()
        self.assertTrue(all(r.is_done or r.cancelled_at is not None for r in reqs))
        self.assertFalse(engine.executor.operation_queue.tasks)
        self.assertFalse(engine.executor.queue.owners)
        self.assertFalse(engine.trace_session.request_tails)
        events = list(engine.trace_session.events())
        validate_resource_capacity(events, {})
        return list(unique_executions(events))

    def test_overlapping_synchronized_domains_serialize_on_the_shared_device(self):
        dep = layout(
            dict(default="p", decode="d"),
            p=dict(devices=[0, 1], dp=2),
            d=dict(devices=[1, 2], dp=2),
        )
        self.model = self.hardware.model("moe-toy")
        engine = self.engine(dep, dp_lockstep=True, dp_sync_interval=1)
        self.issue(engine, [Request(i, 16, 2, 16) for i in range(4)])
        engine.env.run()
        engine.raise_if_failed()
        events = list(engine.trace_session.events())
        validate_resource_capacity(events, {})
        self.assertFalse(engine.trace_session.request_tails)
        self.assertEqual(
            {"prefill", "decode"},
            {e.phase for e in events if "worker:1" in e.resource_ids},
        )

    def test_one_physical_launch_preserves_individual_returns(self):
        engine = self.engine(remote(tp=2))
        events = self.serve(engine)
        for name in ("gate_proj+up_proj", "activation", "down_proj", "all_reduce"):
            selected = [
                e
                for e in events
                if e.layer_id == 0
                and e.operation == name
                and e.worker_id == 2
                and e.event_type != "transfer"
            ]
            self.assertEqual([e.token_count for e in selected], [32])
            self.assertIsNotNone(selected[0].execution_group_id)
        self.assertEqual(selected[0].payload_bytes, 32 * 4096 * 2)
        self.assertEqual(
            [
                e.payload_bytes
                for e in events
                if e.layer_id == 0 and e.worker_id == 2 and e.event_type == "transfer"
            ],
            [16 * 4096 * 2] * 2,
        )

    def test_ready_deadline_cap_and_credit_are_independent(self):
        for settings in (dict(wait=0), dict(wait=5), dict(cap=16), dict(credit=1)):
            with self.subTest(**settings):
                events = self.serve(self.engine(remote(**settings)))
                self.assertEqual(
                    [
                        e.token_count
                        for e in events
                        if e.layer_id == 0 and e.operation == "gate_proj+up_proj"
                    ],
                    [16, 16],
                )
        events = self.serve(self.engine(remote(cap=10)))
        self.assertCountEqual(
            [
                e.token_count
                for e in events
                if e.layer_id == 0 and e.operation == "gate_proj+up_proj"
            ],
            [10, 6, 10, 6],
        )

    def test_early_batch_does_not_leave_a_clock_event(self):
        engine = self.engine(remote(wait=20000))
        events = self.serve(engine)
        self.assertEqual(engine.env.now, max(e.end_at for e in events))

    def test_cancel_before_and_during_service_preserves_the_other_owner(self):
        for when, rows in ((70e-6, 16), (85e-6, 32)):
            with self.subTest(when=when):
                events = self.serve(self.engine(remote()), cancel_at=when)
                gates = [e for e in events if e.operation == "gate_proj+up_proj"]
                self.assertEqual(gates[0].token_count, rows)
                self.assertEqual(gates[-1].token_count, 16)
                self.assertEqual(gates[-1].details["request_ids"], (1,))

    def test_expired_members_do_not_batch_after_a_busy_device_becomes_free(self):
        engine = self.engine(remote(wait=0, cap=64, credit=4, dp=4))
        events = self.serve(engine, sizes=(16,) * 4)
        gates = [
            e for e in events if e.layer_id == 0 and e.operation == "gate_proj+up_proj"
        ]
        self.assertEqual([e.token_count for e in gates], [16] * 4)

    def test_recovery_is_decode_on_both_execution_paths(self):
        for dep in (
            layout(dict(default="local")),
            layout(dict(default="local", ffn="remote")),
        ):
            engine = self.engine(dep)
            r = Request(0, 16, 3, 16)
            r.generation_idx = 1
            r.prepare_recompute()
            r.scheduled_tokens = r.scheduled_query_tokens = 17
            engine.env.process(engine.executor.execute(engine.workers[0], [r]))
            engine.env.run()
            events = list(engine.trace_session.events())
            self.assertTrue(events)
            for event in events:
                self.assertEqual(event.phase, "decode")
                self.assertEqual(event.details["recompute_request_ids"], (0,))
                self.assertEqual(event.details["context_build_request_ids"], (0,))

    def expert_work(self, sizes, *, lockstep=False, histograms=None, policy=None):
        self.model = self.hardware.model("moe-toy")
        count = max(2, len(sizes))
        p = dict(devices=list(range(count)), dp=count, ep=2)
        if policy:
            p["batching"] = policy
        engine = self.engine(layout(dict(default="p"), p=p), dp_lockstep=lockstep)
        keys = []
        for w in engine.workers:
            backend = w.latency_backend

            def record(key, original=backend.moe_query, rank=w.dp_rank):
                keys.append((rank, key["num_tokens"]))
                return original(key)

            backend.moe_query = record
        reqs = [
            Request(
                i,
                n,
                1,
                16,
                prefill_expert_histogram=histograms[i] if histograms else None,
            )
            for i, n in enumerate(sizes)
        ]
        self.issue(engine, reqs)
        engine.env.run()
        engine.raise_if_failed()
        self.assertTrue(all(r.is_done for r in reqs))
        self.assertEqual(
            sum(w.latency_backend.moe_stats.routed_token_count for w in engine.workers),
            sum(sizes) * 2,
        )
        return keys, list(engine.trace_session.events())

    def test_expert_group_prices_only_ready_rows(self):
        for sizes, expected in (((16,), {16}), ((16, 16), {32}), ((16, 8), {16, 8})):
            keys, events = self.expert_work(sizes)
            self.assertEqual({tokens for _, tokens in keys}, expected)
            validate_resource_capacity(events, {})
            self.assertEqual(
                {
                    e.details["shape"]["num_tokens"]
                    for e in events
                    if e.operation == "moe_module"
                },
                expected,
            )

    def test_ep_respects_service_limits(self):
        for limit, credit in ((16, 2), (32, 1), (8, 2)):
            keys, _ = self.expert_work(
                [16, 16], policy=dict(max_tokens=limit, max_inflight=credit)
            )
            self.assertEqual({tokens for _, tokens in keys}, {min(16, limit)})

    def test_lockstep_uses_valid_rows_and_combines_route_counts_by_ep_group(self):
        keys, _ = self.expert_work([16], lockstep=True)
        self.assertEqual({n for _, n in keys}, {16})
        keys, _ = self.expert_work([16, 8, 4, 2], lockstep=True)
        self.assertEqual(dict(keys), {0: 24, 1: 24, 2: 6, 3: 6})
        keys, _ = self.expert_work(
            [16, 16], lockstep=True, histograms=[{0: 16, 1: 16}, {2: 16, 3: 16}]
        )
        self.assertEqual({n for _, n in keys}, {32})
