"""A result can be loaded, summarized and exported without rerunning a workload."""

import json
import tempfile
import unittest
from pathlib import Path

from tests.support.cli import run_quiet, simulation_args
from TokenSim.results import LLMResult


class ResultTest(unittest.TestCase):
    def test_round_trip_with_trace_and_optional_sections(self):
        for cluster in (
            "1_a100/h1.json",
            "af/decode_half_duplex.json",
            "8_a100/p2d5.json",
        ):
            with self.subTest(cluster=cluster), tempfile.TemporaryDirectory() as path:
                args = simulation_args(
                    path,
                    cluster="data/clusters/" + cluster,
                    model="llama-3-8b",
                    request_count=2,
                    trace_mode="full",
                    batching="paged-attn",
                    latency_backend="operator_table",
                    latency_fallback="analytical_only",
                )
                engine = run_quiet(args)
                file = Path(path) / "result_inf.json"
                expected = json.loads(file.read_text())
                self.assertIsNone(expected["qps"])
                self.assertIn("trace", expected)
                self.assertEqual(expected["simulation_elapsed_s"], engine.env.now)
                restored = LLMResult.from_file(file)
                self.assertEqual(restored.to_dict(), expected)
                self.assertEqual(restored.summary(), engine.result.summary())
                self.assertNotIn("trace", restored.summary())

    def test_cutoff_keeps_unfinished_ids_and_clock(self):
        with tempfile.TemporaryDirectory() as path:
            engine = run_quiet(simulation_args(path, sim_time=1e-7))
            result = engine.result
            self.assertEqual(result.termination_reason, "sim_time_limit")
            self.assertEqual(result.simulation_elapsed_s, 1e-7)
            self.assertTrue(result.notdone)
            self.assertEqual(result.summary()["request_time"]["p50"], None)
