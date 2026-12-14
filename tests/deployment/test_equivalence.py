"""Regression checks for physically equivalent plans and shared resources."""

from collections import defaultdict
from dataclasses import replace

from TokenSim import Deployment, Simulation, Workload, compile_plan
from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.config.workload_config import WorkloadConfig
from TokenSim.errors import ConfigurationError
from TokenSim.hardware.links import LinkCatalog

from .test_execution import ExecutionFixture, layout


def requests(count=2, *, output=2, qps=1000):
    return Workload(
        request_count=count,
        config=WorkloadConfig(prefill_mean_len=16, decode_mean_len=output, qps=qps),
    )


def device_layout(devices, **parallel):
    return Deployment.from_mapping(
        dict(
            hardware=dict(
                count=len(devices), device=devices, topology="hgx_h100_8x_ndr"
            ),
            pools=dict(p=dict(devices=list(range(len(devices))), **parallel)),
            placement=dict(default="p"),
        )
    )


class EquivalentPlans(ExecutionFixture):
    def check_costs(self, base, actual, *, remote=False):
        self.assertEqual(
            base.result.operator_step_count, actual.result.operator_step_count
        )
        extra = 0
        for key, value in base.result.operator_component_seconds.items():
            cost = actual.result.operator_component_seconds[key]
            if remote and key == "comm":
                extra = cost - value
                self.assertGreater(extra, 0)
            else:
                self.assertAlmostEqual(value, cost, places=12, msg=key)
        self.assertAlmostEqual(base.env.now + extra, actual.env.now, places=12)

    def test_alias_and_explicit_layer_counts_do_not_split_a_mixed_batch(self):
        self.work = requests()
        self.config = replace(self.config, decode_context_bucket=1)
        p = dict(devices=[0])
        base, _ = self.simulate(layout(dict(default="p"), p=p))
        self.assertEqual(base.result.operator_step_count, 3)
        for dep in (
            layout(dict(default="p"), p=dict(**p, layer_counts=[32])),
            layout(dict(default="p", ffn="alias"), p=p, alias=p),
        ):
            actual, _ = self.simulate(dep)
            self.assertTrue(actual.plan.shared_batch)
            self.assertEqual(actual.plan.budgets, base.plan.budgets)
            self.check_costs(base, actual)

    def test_mixed_rows_and_buckets_match_across_a_remote_ffn(self):
        self.work = requests()
        for bucket in (1, 128):
            with self.subTest(bucket=bucket):
                self.config = replace(self.config, decode_context_bucket=bucket)
                base, _ = self.simulate(layout(dict(default="local")))
                split, events = self.simulate(
                    layout(dict(default="local", ffn="remote"))
                )
                self.check_costs(base, split, remote=True)

                def rows(op):
                    return [
                        (e["phase"], e["token_count"])
                        for e in events
                        if e["operation"] == op
                    ]

                self.assertEqual(
                    rows("final_norm"), [("prefill", 16), ("mixed", 17), ("decode", 1)]
                )
                self.assertEqual(
                    rows("lm_head"), [("prefill", 1), ("mixed", 2), ("decode", 1)]
                )

    def test_unassigned_device_does_not_join_tp(self):
        p = dict(devices=[0, 1], tp=2)
        base, _ = self.simulate(layout(dict(default="p"), p=p))
        extra, _ = self.simulate(layout(dict(default="p"), p=p, idle=dict(devices=[2])))
        self.assertEqual(extra.workers[0].parallel_communicator.tp_group(), (0, 1))
        self.assertNotIn(2, extra.plan.groups)
        self.check_costs(base, extra)

    def test_equivalent_expert_rule_keeps_mixed_batch(self):
        self.model = self.hardware.model("moe-toy")
        self.work = requests(qps=100000)
        for tp in (1, 2):
            p = dict(devices=list(range(tp)), tp=tp)
            base, _ = self.simulate(layout(dict(default="p"), p=p))
            rule = dict(phase="decode", expert=0, pool="p")
            extra, _ = self.simulate(layout(dict(default="p", rules=[rule]), p=p))
            self.assertTrue(extra.plan.shared_batch)
            self.check_costs(base, extra)

    def test_unused_decode_pool_preserves_prefill_cost_and_capacity(self):
        self.work = requests(1, output=1)
        for name, ep in (
            ("llama-3-8b", 1),
            ("moe-toy", 1),
            ("moe-toy", 2),
            ("bert-base", 1),
        ):
            with self.subTest(model=name, ep=ep):
                p = dict(devices=[0, 1], tp=2, ep=ep)
                self.model = self.hardware.model(name)
                base, _ = self.simulate(layout(dict(default="p"), p=p))
                placed, _ = self.simulate(
                    layout(
                        dict(default="p", decode="d"),
                        p=p,
                        d=dict(devices=[2, 3], tp=2, ep=ep),
                    )
                )
                self.check_costs(base, placed)
                self.assertEqual(base.plan.budgets[0], placed.plan.budgets[0])
                self.assertEqual(
                    base.plan.page_limits["p", 0], placed.plan.page_limits["p", 0]
                )

    def test_fused_experts_reuse_input_and_consume_top_k_routes(self):
        self.model = self.hardware.model("moe-toy")
        self.work = requests(1, output=1)
        for router in ("local", "remote"):
            dep = layout(dict(default="local", ffn="remote", router=router))
            engine, events = self.simulate(dep)
            inputs = [
                e["payload_bytes"]
                for e in events
                if e["operation"] == "activation"
                and e["layer_id"] == 1
                and e["worker_id"] == 0
            ]
            self.assertCountEqual(
                inputs, [16 * 128 * 2] + ([16 * 2 * 8] if router == "local" else [])
            )
            transfers = engine.plan.transfers(
                "prefill", 1, "router", "routed_experts", rows=16
            )
            self.assertEqual(
                sum(t.nbytes for t in transfers), 16 * 2 * 8 if router == "local" else 0
            )

    def test_slowest_tp_rank_controls_compute_regardless_of_order(self):
        devices = ["h100_sxm", "h20"]
        first, _ = self.simulate(device_layout(devices, tp=2))
        other, _ = self.simulate(device_layout(devices[::-1], tp=2))
        self.check_costs(first, other)


class PhysicalLimits(ExecutionFixture):
    def compile(self, dep, **options):
        return compile_plan(self.model, dep, hardware=self.hardware, **options)

    def test_shared_kv_owner_retains_full_prefill_heads(self):
        rule = dict(
            phase="decode", layers=[1, 32], operation="attention_kernel", pool="a"
        )
        plan = self.compile(
            layout(
                dict(default="p", rules=[rule]),
                p=dict(devices=[0]),
                a=dict(devices=[0, 1], tp=2),
            )
        )
        budget = plan.budgets[0]
        self.assertEqual(budget.kv_per_token, 32 * 2 * 8 * 128 * 2)
        self.assertEqual(
            plan.page_limits["p", 0], budget.available // (16 * budget.kv_per_token)
        )
        self.assertEqual(plan.cache_configs[0].num_gpu_blocks, plan.page_limits["p", 0])

    def test_pipeline_page_limit_is_independent_of_rank_order(self):
        devices = ["h100_sxm", "rtx_4090"]
        for order in (devices, devices[::-1]):
            plan = self.compile(device_layout(order, pp=2))
            minimum = min(
                b.available // (16 * b.kv_per_token) for b in plan.budgets.values()
            )
            self.assertEqual(plan.page_limits["p", 0], minimum)
            self.assertTrue(
                all(c.num_gpu_blocks <= minimum for c in plan.cache_configs.values())
            )
        for counts in ([12, 20], [20, 12]):
            plan = self.compile(
                device_layout(["h100_sxm"] * 2, pp=2, layer_counts=counts),
                config=self.config,
            )
            self.assertEqual(
                plan.page_limits["p", 0], (64 << 20) // (20 * 2 * 8 * 128 * 2 * 16)
            )

    def test_reject_static_problems_during_compilation(self):
        dep = layout(dict(default="p"), p=dict(devices=[0]))
        with self.assertRaisesRegex(ConfigurationError, "parallelism"):
            self.compile(dep, parallel=ParallelConfig(data_parallel_size=2))
        with self.assertRaisesRegex(ConfigurationError, "elementwise"):
            self.compile(
                dep,
                config=replace(
                    self.config,
                    latency_backend_type="operator_table",
                    latency_fallback="table_only",
                ),
            )
        self.model = self.hardware.model("llama-3-70b")
        with self.assertRaisesRegex(ConfigurationError, "fit"):
            self.compile(dep)
        self.model = self.hardware.model("moe-toy")
        with self.assertRaisesRegex(ConfigurationError, "collective"):
            self.compile(
                device_layout(["groqchip_v1"] * 2, tp=2),
                config=replace(
                    self.config,
                    latency_backend_type="operator_table",
                    latency_fallback="table_only",
                    operator_backend="analytical",
                ),
            )


class PhysicalNetwork(ExecutionFixture):
    def check_ports(self, events, flows=()):
        intervals = defaultdict(list)
        for event in events:
            if event["operation"] == "kv_transfer" or event["event_type"] not in (
                "collective",
                "transfer",
            ):
                continue
            ports = [p for p in event["resource_ids"] if not p.startswith("worker:")]
            self.assertTrue(ports)
            for port in ports:
                intervals[port].append(
                    (event["start_at"], event["end_at"], event["event_type"])
                )
        for flow in flows:
            for port in flow["resource_ids"]:
                intervals[port].append((flow["start"], flow["end"], "transfer"))
        shared = 0
        for port, values in intervals.items():
            if len({kind for _, _, kind in values}) > 1:
                shared += 1
            end = 0
            for start, stop, _ in sorted(values):
                self.assertGreaterEqual(start, end, msg=port)
                end = stop
        self.assertGreater(shared, 0)

    def test_shared_tp_ffn_and_activation_transfers_use_same_ports(self):
        self.work = requests()
        dep = layout(
            dict(default="p", ffn="f"),
            p=dict(devices=[0, 1], dp=2),
            f=dict(devices=[2, 3], tp=2),
        )
        _, events = self.simulate(dep)
        self.check_ports(events)
        links = LinkCatalog(
            replace(link, duplex="half") for link in self.hardware.links
        )
        _, half = self.simulate(dep, hardware=replace(self.hardware, links=links))
        self.check_ports(half)
        for event in half:
            if event["event_type"] == "transfer" and event["operation"] == "activation":
                self.assertTrue(all(":link:" in key for key in event["resource_ids"]))

    def test_hierarchical_collectives_and_kv_use_same_ports(self):
        self.work = requests()
        dep = Deployment.from_mapping(
            dict(
                hardware=dict(count=16, device="h100_sxm", topology="hgx_h100_8x_ndr"),
                pools=dict(
                    p=dict(devices=[0, 1, 8, 9], tp=4),
                    d=dict(devices=[2, 3, 10, 11], tp=4),
                ),
                placement=dict(default="p", decode="d"),
            )
        )
        engine, events = self.simulate(dep)
        self.assertTrue(
            {"all_reduce", "all_gather"} <= {e["operation"] for e in events}
        )
        self.check_ports(events, engine.result.pd_transport["network"]["completed"])
        untraced = Simulation(
            model=self.model,
            workload=self.work,
            deployment=dep,
            hardware=self.hardware,
            config=replace(self.config, trace={"mode": "off"}),
            results_path=self.path,
        ).run()
        self.assertEqual(untraced.duration, engine.result.duration)
        self.assertEqual(untraced.pd_transport, engine.result.pd_transport)
