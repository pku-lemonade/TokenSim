"""Global recording across execution modes without changing serving results."""

from contextlib import ExitStack, redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import simpy

from tests.support.cli import run_quiet, simulation_args
from TokenSim.cli import build_parser, main
from TokenSim.config.simulation import SimulationConfig
from TokenSim.errors import SimulationStateError
from TokenSim.config.config import KVTransferConfig, ClusterConfig
from TokenSim.scheduler.engine import LLMEngine
from TokenSim.operator_data.workload import work_for_table
from TokenSim.trace.config import TraceConfig
from TokenSim.workload.source import LLMSource
from tests.protocol.support.config import _cluster, _with_prefill_pool, _cluster_dict
from tests.protocol.support.execution import af_test_hardware, _run_request
from tests.protocol.support.model import _engine, _moe
from tests.support.hardware import make_hardware, make_model
from TokenSim.workload.request import Request


class ServingTraceTest(unittest.TestCase):

    def test_cached_layer_groups_expand_in_global_model_order(self):
        model = replace(make_model(), attention_windows=(4, 0, 4, 0))
        times = []
        for mode in ("off", "full"):
            hardware = make_hardware(models=[model])
            cluster = ClusterConfig(
                num_workers=1,
                networks={"local": "nvlink-test"},
                worker_groups=[
                    {
                        "role": "hybrid",
                        "hardware": "TestGPU",
                        "num_workers": 1,
                        "network": "local",
                    }
                ],
            )
            env = simpy.Environment()
            engine = LLMEngine(
                env,
                KVTransferConfig.default(),
                model,
                cluster,
                hardware,
                config=SimulationConfig(
                    trace={"mode": mode}, latency_fallback="analytical_only"
                ),
            )
            request = Request(1, 4, 1, 16)
            request.arrive(env)
            engine.add_requests_burst([request])
            env.run()
            engine.raise_if_failed()
            times.append(env.now)
            if mode == "full":
                order = list(
                    dict.fromkeys(
                        event.layer_id
                        for event in engine.trace_session.events()
                        if event.layer_id >= 0
                    )
                )
                self.assertEqual(order, [0, 1, 2, 3])
        self.assertEqual(times[0], times[1])

    def run_cli(self, directory, mode, *extra):
        args = simulation_args(directory, *extra, request_count=2, trace_mode=mode)
        engine = run_quiet(args)
        result = json.loads((Path(directory) / "result_inf.json").read_text())
        result.pop("simulator_wall_time")
        result.pop("trace", None)
        return engine, result

    def test_recording_modes_preserve_dense_and_moe_results(self):
        for extra in (
            (),
            (
                "--model",
                "data/models/moe-toy.yaml",
                "--cluster",
                "data/clusters/8_a100/moe_tp2_dp4.json",
            ),
        ):
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as directory:
                results = []
                for mode in ("off", "validate", "full"):
                    path = Path(directory) / mode
                    with ExitStack() as checks:
                        if mode == "off":
                            for target in ("TraceSession", "TraceEvent"):
                                checks.enter_context(
                                    patch(
                                        "TokenSim.trace.session." + target,
                                        side_effect=AssertionError(
                                            "trace object constructed"
                                        ),
                                    )
                                )
                        engine, result = self.run_cli(path, mode, *extra)
                    results.append(result)
                    if mode == "off":
                        self.assertIsNone(engine.trace_session)
                    elif mode == "validate":
                        self.assertEqual(
                            engine.trace_session.recorder.events.retained_count, 0
                        )
                    else:
                        trace = json.loads((path / "result_inf.trace.json").read_text())
                        rows = [row for row in trace["traceEvents"] if row["ph"] == "X"]
                        self.assertTrue(rows)
                        self.assertTrue(
                            all(
                                row["args"]["dataset_version"] != "test-stub"
                                for row in rows
                            )
                        )
                        self.assertIn("attention", {row["name"] for row in rows})
                        self.assertTrue(all(row["dur"] >= 0 for row in rows))
                        self.assertFalse(trace["metadata"]["incomplete"])
                        recorded = engine.trace_session.recorder.events_for(0)
                        scope = [
                            e for e in recorded if e.worker_id == recorded[0].worker_id
                        ]
                        names = [e.operation for e in scope]
                        self.assertEqual(names[0], "embedding_lookup")
                        self.assertEqual(names.count("embedding_lookup"), 1)
                        self.assertEqual(names[-1], "token_selection")
                        layer = [e.operation for e in scope if e.layer_id == 0]
                        self.assertLess(layer.index("qkv"), layer.index("attention"))
                        self.assertLess(layer.index("attention"), layer.index("output"))
                        if extra:
                            self.assertEqual(names[1], "all_reduce")
                            self.assertEqual(
                                names[-3:], ["lm_head", "all_gather", "token_selection"]
                            )
                            self.assertEqual(names.count("all_gather"), 1)
                            self.assertEqual(
                                scope[1].details["collective_scope"], "tp_embedding"
                            )
                        else:
                            self.assertLess(
                                layer.index("ffn_norm"), layer.index("ffn_up")
                            )
                            self.assertLess(
                                layer.index("ffn_up"), layer.index("ffn_down")
                            )
                            norm = next(e for e in scope if e.operation == "final_norm")
                            self.assertEqual(norm.details["shape"]["num_tokens"], 32)
                self.assertEqual(results[0], results[1])
                self.assertEqual(results[0], results[2])

    def test_pd_transfer_has_producer_and_decode_dependencies(self):
        for endpoint in (False, True):
            with (
                self.subTest(endpoint=endpoint),
                tempfile.TemporaryDirectory() as directory,
            ):
                path = Path(directory)
                args = ["--cluster", "data/clusters/8_a100/p2d5.json"]
                if endpoint:
                    config = path / "endpoint.json"
                    config.write_text(
                        json.dumps(
                            {
                                "kv_connector": "P2PConnector",
                                "kv_connector_extra_config": {
                                    "pd_endpoint_limits": {
                                        "send_bytes_per_second": 1e10,
                                        "receive_bytes_per_second": 1e10,
                                        "fabric_bytes_per_second": 1e10,
                                    }
                                },
                            }
                        )
                    )
                    args += [
                        "--batching",
                        "paged-attn",
                        "--kv_transfer_config",
                        str(config),
                    ]

                engine, result = self.run_cli(path / "full", "full", *args)
                _, baseline = self.run_cli(path / "off", "off", *args)
                self.assertEqual(result, baseline)
                session = engine.trace_session
                events = list(session.events())
                transfers = [
                    event for event in events if event.operation == "kv_transfer"
                ]
                self.assertTrue(transfers)
                by_id = {event.node_id: event for event in events}
                for transfer in transfers:
                    self.assertTrue(transfer.predecessor_ids)
                    self.assertGreater(transfer.payload_bytes, 0)
                    self.assertTrue(
                        all(
                            by_id[key].end_at <= transfer.start_at + 1e-12
                            for key in transfer.predecessor_ids
                        )
                    )
                    self.assertTrue(
                        any(
                            transfer.node_id in event.predecessor_ids
                            for event in events
                            if event.phase == "decode"
                        )
                    )
                if endpoint:
                    summary = json.loads(
                        (path / "full" / "pd_transport.json").read_text()
                    )
                    self.assertEqual(summary, result["pd_transport"])
                archive_path = session.recorder.archive.path
                self.assertTrue(archive_path.is_file())
                session.close()
                self.assertFalse(archive_path.exists())
                with self.assertRaisesRegex(SimulationStateError, "session is closed"):
                    list(session.events())

    def test_partial_prefill_normalizes_hidden_rows_without_logits(self):
        with tempfile.TemporaryDirectory() as directory:
            engine, _ = self.run_cli(
                directory,
                "full",
                "--request_count",
                "1",
                "--batching",
                "paged-attn",
                "--max_num_batched_tokens",
                "8",
                "--prefill_mean_len",
                "32",
                "--prefill_range_len",
                "0",
            )
            events = engine.trace_session.recorder.events_for(0)
            norm = next(event for event in events if event.operation == "final_norm")
            self.assertEqual(norm.details["shape"]["num_tokens"], 8)
            names = {event.operation for event in events}
            self.assertIn("embedding_lookup", names)
            self.assertFalse(names & {"lm_head", "all_gather", "token_selection"})

    def test_af_and_ordinary_prefill_share_one_export(self):
        with tempfile.TemporaryDirectory() as directory:
            times = []
            for mode in ("off", "validate", "full"):
                cluster = _with_prefill_pool(ClusterConfig(**_cluster_dict()))
                cluster.af.latency_provider = "operator_table"
                hardware = af_test_hardware(layers=1, capacity_gib=0.1)
                env = simpy.Environment()
                engine = LLMEngine(
                    env,
                    KVTransferConfig.default(),
                    hardware.model("TestModel"),
                    cluster,
                    hardware,
                    config=SimulationConfig(
                        trace=TraceConfig(mode=mode),
                        block_size=4,
                        latency_fallback="analytical_only",
                        batching="paged-attn",
                    ),
                )
                request = _run_request(env, engine)
                times.append(
                    (request.prefill_latency, request.decode_time_sum, env.now)
                )
                if mode == "full":
                    descriptor = engine.trace_session.export(directory)
                    rows = [
                        row
                        for row in json.loads(Path(descriptor["path"]).read_text())[
                            "traceEvents"
                        ]
                        if row["ph"] == "X"
                    ]
                    self.assertEqual(
                        {"prefill", "decode"}, {row["args"]["phase"] for row in rows}
                    )
                    self.assertTrue(
                        any(
                            row["args"].get("details", {}).get("parent_id")
                            for row in rows
                        )
                    )
                elif mode == "off":
                    self.assertFalse(engine.executor.trace.enabled)
            self.assertEqual(times[0], times[1])
            self.assertEqual(times[0], times[2])

    def test_bounded_run_does_not_export_predicted_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            engine, _ = self.run_cli(directory, "full", "--sim_time", "0.000001")
            data = json.loads((Path(directory) / "result_inf.trace.json").read_text())
            self.assertTrue(data["metadata"]["incomplete"])
            partial = [row for row in data["traceEvents"] if row["ph"] == "X"]
            self.assertTrue(partial)
            self.assertTrue(
                all(row["args"]["details"]["incomplete"] for row in partial)
            )
            self.assertTrue(
                all(
                    row["ts"] + row["dur"] <= engine.env.now * 1e6 + 1e-8
                    for row in data["traceEvents"]
                    if row["ph"] == "X"
                )
            )

    def test_moe_prefill_work_shape_and_burst_strict_json_reporting(self):
        env, engine = _engine(
            _cluster(a_tp=1, a_dp=1, f_tp=1, f_dp=1, f_ep=1),
            moe_config=_moe(),
            trace=dict(mode="full"),
        )
        req = Request(0, 8, 2, block_size=4)
        env.process(LLMSource(env, engine, [req], 1, "burst"))
        env.run()
        engine.raise_if_failed()
        rows = [
            e
            for e in engine.trace_session.recorder.events
            if e.operation == "moe_module" and e.phase == "prefill"
        ]
        self.assertEqual(
            work_for_table("moe", rows[0].details["shape"]).flops, 8 * 2 * 16 * 32 * 6
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            data = path / "requests.json"
            data.write_text(json.dumps([[16, 1], [16, 1], [16, 2]]))
            workload = path / "workload.json"
            workload.write_text(
                json.dumps({"decode_token_latency": {"p50": 0.0, "max": 0.0}})
            )
            args = build_parser().parse_args(
                [
                    "--distribution",
                    "burst",
                    "--latency_backend",
                    "analytical",
                    "--request_count",
                    "3",
                    "--workload_type",
                    "json_pairs",
                    "--dataset_path",
                    str(data),
                    "--workload_config",
                    str(workload),
                    "--verbose",
                    "none",
                    "--results_path",
                    directory,
                ]
            )
            with redirect_stdout(io.StringIO()):
                main(args)
            result = json.loads(
                (path / "result_inf.json").read_text(),
                parse_constant=lambda v: (_ for _ in ()).throw(AssertionError(v)),
            )
            self.assertIsNone(result["qps"])
            self.assertEqual(result["slo"]["decode_token_latency"]["sample_count"], 1)
            self.assertEqual(result["slo"]["goodput_requests"], 2)
