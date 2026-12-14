"""Small physical placement and execution checks with independent byte counts."""

from contextlib import redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from TokenSim import Deployment, Model, Simulation, Workload, compile_plan
from TokenSim.cli import build_parser, main
from TokenSim.config.parallel_config import ParallelConfig
from TokenSim.config.simulation import SimulationConfig
from TokenSim.config.workload_config import WorkloadConfig
from TokenSim.deployment.tensors import copies, kv_transfers
from TokenSim.hardware import HardwareContext
from TokenSim.results import LLMResult
from TokenSim.errors import ConfigurationError

ROOT = Path(__file__).resolve().parents[2]


def layout(placement, **pools):
    return Deployment.from_mapping(
        dict(
            hardware=dict(count=8, device="h100_sxm", topology="hgx_h100_8x_ndr"),
            pools=pools or dict(local=dict(devices=[0]), remote=dict(devices=[1])),
            placement=placement,
        )
    )


class ExecutionFixture(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hardware = HardwareContext.load(ROOT / "data")
        cls.model = cls.hardware.model("llama-3-8b")

    def setUp(self):
        path = TemporaryDirectory()
        self.addCleanup(path.cleanup)
        self.path = Path(path.name)
        self.config = SimulationConfig(
            batching="paged-attn",
            latency_backend_type="analytical",
            kv_cache_memory_bytes=64 << 20,
            trace={"mode": "full"},
        )
        self.work = Workload(
            config=WorkloadConfig(
                prefill_mean_len=16, decode_mean_len=2, distribution="burst"
            ),
            request_count=1,
        )

    def simulate(self, deployment, **changes):
        base = Simulation(
            model=self.model,
            workload=self.work,
            deployment=deployment,
            hardware=self.hardware,
            config=self.config,
            results_path=self.path,
        )
        engine = replace(base, **changes).execute()
        self.addCleanup(engine.trace_session.close)
        self.assertEqual(
            engine.result.notdone, [] if "sim_time" not in changes else [0]
        )
        events = [
            r["args"]
            for r in json.loads(Path(engine.result.trace["path"]).read_text())[
                "traceEvents"
            ]
            if r.get("ph") == "X"
        ]
        return engine, events


class ExecutionTest(ExecutionFixture):
    def test_placement_api_and_legacy_cli_overrides(self):
        legacy = Deployment.load(ROOT / "data/clusters/8_h100/tp8.json")
        override = ParallelConfig(tensor_parallel_size=4, pipeline_parallel_size=2)
        plan = compile_plan(
            self.model, legacy, parallel=override, hardware=self.hardware
        )
        self.assertEqual(
            plan.placement.lookup("decode", 22, "o_proj").devices, (4, 5, 6, 7)
        )
        self.assertEqual(legacy.cluster.parallel_config.tensor_parallel_size, 8)
        self.assertEqual(plan.cluster, legacy.cluster)

    def test_cli_and_python_use_one_plan_and_result(self):
        path = ROOT / "data/deployments/paf.yaml"
        args = build_parser().parse_args(
            [
                "--cluster",
                str(path),
                "--model",
                "llama-3-8b",
                "--results_path",
                str(self.path),
                "--request_count",
                "1",
                "--prefill_mean_len",
                "16",
                "--decode_mean_len",
                "2",
                "--distribution",
                "burst",
                "--verbose",
                "none",
                "--kv_cache_memory_bytes",
                str(64 << 20),
                "--latency_backend",
                "analytical",
            ]
        )
        with redirect_stdout(io.StringIO()):
            engine = main(args)
        result = Simulation(
            model=self.model,
            deployment=Deployment.load(path),
            workload=self.work,
            hardware=self.hardware,
            results_path=self.path,
            config=replace(self.config, trace={"mode": "off"}),
        ).run()
        self.assertEqual(engine.result.duration, result.duration)
        self.assertEqual(engine.result.batching, "paged-attn")
        self.assertEqual(
            LLMResult.from_file(self.path / "result_inf.json").to_dict(),
            result.to_dict(),
        )
        flows = result.pd_transport["network"]["completed"]
        self.assertEqual([(f["source"], f["target"]) for f in flows], [(0, 2), (1, 3)])
        self.assertEqual(sum(f["bytes"] for f in flows), 16 * 32 * 2 * 8 * 128 * 2)
        self.assertEqual(result.pd_transport["receiver_reserved_pages"], 0)
        self.assertEqual(result.pd_transport["pinned_source_pages"], 0)

    def test_kv_repartition_and_replication(self):
        dep = layout(
            dict(default="p", decode="d"),
            p=dict(devices=[0, 1], tp=2),
            d=dict(devices=[2, 3, 4, 5], tp=4),
        )
        plan = compile_plan(self.model, dep, hardware=self.hardware)
        shards = kv_transfers(plan, self.model, 0, 0, 16)
        self.assertEqual(
            [(x.source, x.target) for x in shards], [(0, 2), (0, 3), (1, 4), (1, 5)]
        )
        self.assertEqual({x.nbytes for x in shards}, {16 * 32 * 2 * 2 * 128 * 2})
        self.assertEqual(
            copies((1, 2), (1, 2), 8, src_sharded=True, dst_sharded=True), ()
        )
        self.assertEqual(
            sum(
                x.nbytes
                for x in copies(
                    (1, 2), (3, 4, 5, 6), 8192, src_sharded=True, dst_sharded=True
                )
            ),
            8192,
        )

    def test_changed_layer_requires_one_kv_handoff(self):
        dep = layout(
            dict(
                default="local",
                rules=[
                    dict(phase="decode", layer=1, operation="attention", pool="remote")
                ],
            )
        )
        work = replace(self.work, config=replace(self.work.config, decode_mean_len=3))
        engine, events = self.simulate(dep, workload=work)
        self.assertFalse(engine.plan.disaggregated)
        moves = [e for e in events if e["operation"] == "kv_handoff"]
        self.assertEqual([e["payload_bytes"] for e in moves], [16 * 2 * 8 * 128 * 2])
        decode = next(
            e
            for e in events
            if e["layer_id"] == 1
            and e["phase"] == "decode"
            and e["operation"] == "attention_kernel"
        )
        self.assertEqual(decode["worker_id"], 1)
        self.assertGreaterEqual(decode["start_at"], moves[0]["end_at"])

    def test_fused_projection_sends_both_outputs(self):
        dep = layout(dict(default="local", decode=dict(activation="remote")))
        engine, events = self.simulate(dep)
        transfers = [
            e["payload_bytes"]
            for e in events
            if e["event_type"] == "transfer" and e["layer_id"] == 0
        ]
        self.assertEqual(transfers, [2 * 14336 * 2, 14336 * 2])
        self.assertEqual(
            [e["phase"] for e in events if e["operation"] == "token_selection"],
            ["prefill", "decode"],
        )
        self.assertIs(engine.plan.decode.steps[1], engine.plan.decode.steps[2])

    def test_uneven_pipeline_budget(self):
        dep = layout(
            dict(default="g"), g=dict(devices=[0, 1], pp=2, layer_counts=[1, 31])
        )
        engine, events = self.simulate(dep)
        ranks = engine.request_workers
        self.assertEqual([w.cache_config.num_layers_per_rank for w in ranks], [1, 31])
        self.assertEqual(
            [w.cache_config.size_per_token for w in ranks], [4096, 31 * 4096]
        )
        self.assertEqual(len([e for e in events if e["event_type"] == "transfer"]), 2)

    def test_partial_operation_cutoff(self):
        dep = layout(dict(default="local", ffn="remote"))
        engine, events = self.simulate(dep, sim_time=1e-7)
        self.assertEqual(engine.result.termination_reason, "sim_time_limit")
        self.assertTrue(events)
        self.assertTrue(events[-1]["incomplete"])
        self.assertEqual(events[-1]["end_at"], 1e-7)

    def test_prefill_and_decode_can_split_different_operations(self):
        dep = layout(
            dict(
                default="local",
                prefill=dict(ffn="remote"),
                rules=[
                    dict(
                        phase="decode",
                        layers=[30, 32],
                        operation="o_proj",
                        pool="remote",
                    )
                ],
            )
        )
        engine, events = self.simulate(dep)
        self.assertEqual(
            {
                e["layer_id"]
                for e in events
                if e["operation"] == "o_proj" and e["worker_id"] == 1
            },
            {30, 31},
        )
        self.assertEqual(
            {
                e["phase"]
                for e in events
                if e["operation"] == "down_proj" and e["worker_id"] == 1
            },
            {"prefill"},
        )
        self.assertGreater(engine.result.operator_query_count, 0)

    def test_expert_subset_dispatches_only_selected_rows(self):
        dep = layout(dict(default="local", rules=[dict(experts=[0, 2], pool="remote")]))
        model = self.hardware.model("moe-toy")
        engine, events = self.simulate(dep, model=model)
        self.assertEqual(engine.result.moe_routed_token_count, (16 + 1) * 2)
        self.assertEqual(
            {e["worker_id"] for e in events if e["operation"] == "routed_experts"},
            {0, 1},
        )
        metadata = [
            e
            for e in events
            if e["event_type"] == "transfer" and e["payload_bytes"] < 128 * 2
        ]
        self.assertTrue(metadata)
        self.assertTrue(
            all(e["payload_bytes"] == e["token_count"] * 8 for e in metadata)
        )

    def test_ffn_ranks_do_not_partition_attention_heads(self):
        pools = dict(g=dict(devices=[0]), f=dict(devices=list(range(1, 8)), tp=7))
        dep = layout(dict(default="g", ffn="f"), **pools)
        _, events = self.simulate(dep)
        self.assertTrue(any(e["operation"] == "down_proj" for e in events))
        invalid = layout(dict(default="g", qkv_proj="f"), **pools)
        with self.assertRaises(ConfigurationError):
            compile_plan(self.model, invalid, hardware=self.hardware)

    def test_partial_expert_migration_reuses_resident_weights(self):
        model = self.hardware.model("moe-toy")

        def compile_expert(phase):
            rule = dict(expert=0, pool="remote")
            if phase:
                rule["phase"] = phase
            dep = layout(dict(default="local", rules=[rule]))
            return compile_plan(model, dep, hardware=self.hardware).budgets

        both = compile_expert(None)
        decode = compile_expert("decode")
        # Two layers with a gate, up, and down matrix for the selected expert.
        expert_bytes = 2 * 3 * 128 * 64 * 2
        self.assertEqual(both[1].weights, expert_bytes)
        self.assertEqual(decode[1].weights, expert_bytes)
        self.assertEqual(decode[0].weights, both[0].weights + expert_bytes)

    def test_replicated_projection_weights_and_transfers(self):
        model = replace(self.model, num_key_value_heads=1)
        dep = layout(
            dict(default="main", qkv_proj="projection"),
            main=dict(devices=[0, 1], tp=2),
            projection=dict(devices=[2, 3], tp=2),
        )
        engine, events = self.simulate(dep, model=model)
        width = (16 + 1 + 1) * 128
        for device in (2, 3):
            self.assertEqual(engine.plan.budgets[device].weights, 32 * width * 4096 * 2)
        payloads = [
            event
            for event in events
            if event["event_type"] == "transfer" and event["worker_id"] in {2, 3}
        ]
        self.assertEqual(len(payloads), 2 * 2 * 32)
        for event in payloads:
            self.assertEqual(event["payload_bytes"], event["token_count"] * width * 2)

    def test_mapped_pipeline_and_explicit_peer_transfer(self):
        from TokenSim.config.kv_transfer_config import KVTransferConfig

        for parallelism in ("pp", "tp"):
            with self.subTest(parallelism=parallelism):
                dep = layout(
                    dict(default="prompt", decode="token"),
                    prompt=dict(devices=[0, 1], **{parallelism: 2}),
                    token=dict(devices=[2, 3], **{parallelism: 2}),
                )
                engine, _ = self.simulate(
                    dep, kv_transfer=KVTransferConfig(kv_connector="P2PConnector")
                )
                transfer = engine.result.pd_transport
                flows = transfer["network"]["completed"]
                self.assertEqual(
                    [(f["source"], f["target"], f["bytes"]) for f in flows],
                    [(0, 2, 1 << 20), (1, 3, 1 << 20)],
                )
                self.assertEqual(transfer["receiver_reserved_pages"], 0)
                self.assertEqual(transfer["pinned_source_pages"], 0)

    def test_inspect_transfer_matches_executed_dependency(self):
        dep = Deployment.load(ROOT / "data/deployments/paf.yaml")
        plan = compile_plan(self.model, dep, hardware=self.hardware)
        edges = plan.transfers("decode", 0, "ffn_norm", "gate_proj")
        self.assertEqual(
            [(edge.source, edge.target, edge.nbytes) for edge in edges],
            [(2, 4, 8192), (3, 5, 8192), (2, 6, 8192), (3, 7, 8192)],
        )
        self.assertEqual(plan.transfers("prefill", 0, "ffn_norm", "gate_proj"), ())
        with self.assertRaisesRegex(ConfigurationError, "not an input"):
            plan.transfers("decode", 0, "embedding", "gate_proj")
        with self.assertRaisesRegex(ConfigurationError, "replica"):
            plan.transfers("decode", 0, "ffn_norm", "gate_proj", target_replica=1)
        _, events = self.simulate(dep)
        actual = [
            (*event["details"]["participants"], event["payload_bytes"])
            for event in events
            if event["event_type"] == "transfer"
            and event["layer_id"] == 0
            and event["phase"] == "decode"
            and event["worker_id"] in {2, 3}
        ]
        self.assertCountEqual(actual, [(e.source, e.target, e.nbytes) for e in edges])
